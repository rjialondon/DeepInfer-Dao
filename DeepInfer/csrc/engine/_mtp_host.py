"""Serve one C++ MTPVarlen instance with a persistent Dao module and native rank callbacks."""
import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
HEX = frozenset("0123456789abcdef")


def bits(word):
    if len(word) != 16 or any(c not in HEX for c in word):
        raise ValueError("expected 16 lowercase binary64 hex digits")
    return word


class Words:
    def __init__(self, raw):
        self.words = raw.decode("ascii").split()
        self.i = 0

    def word(self):
        if self.i == len(self.words):
            raise ValueError("incomplete MTP frame")
        value = self.words[self.i]
        self.i += 1
        return value

    def integer(self):
        return int(self.word())

    def count(self):
        n = self.integer()
        if n < 0:
            raise ValueError("negative MTP frame length")
        return n

    def vector(self, convert):
        return [convert(self.word()) for _ in range(self.count())]

    def end(self):
        if self.i != len(self.words):
            raise ValueError("extra words in MTP frame")


def parse_frame(raw):
    words = Words(raw)
    name = words.word()
    cmd = [name]
    if name == "curve":
        cmd.append([[words.integer(),bits(words.word())] for _ in range(words.count())])
    elif name == "algo":
        text = words.word()
        if not text.startswith("x"):
            raise ValueError("algorithm name requires x-prefixed hex bytes")
        raw_name = bytes.fromhex(text[1:])
        # Plain ASCII words and the escaped namespace are disjoint. A native std::string
        # may contain embedded zeroes and arbitrary bytes; retain all of them in snapshots.
        cmd.append(raw_name.decode("ascii") if raw_name.isalnum() else "bytes:"+raw_name.hex())
    elif name == "update":
        cmd.extend((words.integer(),words.integer(),bits(words.word()),bits(words.word())))
    elif name == "est_sampler_update":
        cmd.append(bits(words.word()))
    elif name == "est_forward_update":
        cmd.extend((words.integer(),bits(words.word())))
    elif name == "schedule":
        previous = words.integer()
        seqs = []
        for _ in range(words.count()):
            seqs.append({"schedule_cnt":words.integer(), "process_cnt":words.integer(),
                         "has_draft_info":words.integer(), "draft_tokens":words.vector(int),
                         "accept_rates":words.vector(bits), "prev_accept_rates":words.vector(bits)})
        cmd.extend((previous,seqs))
    elif name == "load":
        state = json.loads(base64.b64decode(words.word(),validate=True))
        if not isinstance(state,dict):
            raise ValueError("invalid MTPVarlen snapshot")
        cmd.append(state)
    elif name not in {"new","get","dump","quit","est_sampler_get","est_forward_get"}:
        raise ValueError(f"unknown MTP command {name!r}")
    words.end()
    return cmd


def emit(*words):
    sys.stdout.buffer.write((" ".join(str(v) for v in words)+"\n").encode("ascii"))
    sys.stdout.buffer.flush()


def forward_collective(proc, diagnostics, msg):
    if msg[0] == "allgather":
        _, values = msg
        convert = int
        emit("gather",len(values),*values)
    else:
        _, op, values = msg
        if op not in {"MAX","SUM"}:
            raise ValueError(f"unsupported MTP reduction {op!r}")
        convert = bits
        emit("reduce",op,len(values),*values)
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            raise EOFError("rank callback channel closed during collective")
        response = Words(line)
        name = response.word()
        if name == "values":
            result = response.vector(convert)
            response.end()
            return result
        if name == "abort":
            response.end()
            return ["abort_schedule"]
        if name not in {"schedule","dump","curve","algo","update"}:
            raise ValueError(f"unexpected {name!r} during rank callback")
        cmd = parse_frame(line)
        if name == "schedule":
            cmd[0] = "nested_schedule"
        send_dao(proc,cmd)
        handle_result(proc,diagnostics,name)


def frame_result(op, value):
    if op == "get":
        words = [v for pair in value for v in pair]
        emit("curve",len(value),*words)
    elif op == "schedule":
        if value["error"] == "callback_aborted":
            emit("aborted")
        elif value["error"]:
            emit("assert",value["error"])
        else:
            lengths = value["seqlens_q"]
            emit("lengths",len(lengths),*lengths)
    elif op in {"est_sampler_get","est_forward_get"}:
        if value == "" and op == "est_sampler_get":
            emit("none")
        else:
            emit("value",bits(value))
    elif op == "dump":
        raw=json.dumps(value,ensure_ascii=False,separators=(",",":")).encode("utf-8")
        emit("state",base64.b64encode(raw).decode("ascii"))
    elif value == 1:
        emit("ok")
    else:
        raise ValueError(f"unexpected response to {op!r}")


def send_dao(proc, value):
    proc.stdin.write(json.dumps(value,ensure_ascii=False,separators=(",",":"))+"\n")
    proc.stdin.flush()


def handle_result(proc, diagnostics, name):
    while True:
        line = proc.stdout.readline()
        if not line:
            diagnostics.seek(0)
            raise RuntimeError("Dao exited during "+name+": "+diagnostics.read())
        msg = json.loads(line)
        if not isinstance(msg,list) or not msg:
            raise ValueError("invalid Dao output frame")
        if msg[0] == "result":
            frame_result(name,msg[1])
            break
        if msg[0] not in {"allgather","allreduce"}:
            raise ValueError(f"unknown Dao event {msg[0]!r}")
        send_dao(proc,forward_collective(proc,diagnostics,msg))


def serve():
    executable = os.environ.get("DEEPINFER_DAO_FURNACE")
    if not executable:
        raise RuntimeError("set DEEPINFER_DAO_FURNACE to the Dao executable")
    resolved = shutil.which(executable)
    if resolved is None:
        raise FileNotFoundError(f"cannot execute DEEPINFER_DAO_FURNACE: {executable}")
    furnace = Path(resolved).resolve()
    # The driver resolves imports from its own directory. Its working directory is always temporary.
    with tempfile.TemporaryDirectory(prefix="deepinfer-mtp-", dir="/tmp") as work:
        with tempfile.TemporaryFile(mode="w+",encoding="utf-8",errors="replace",dir=work) as diagnostics:
            with subprocess.Popen([str(furnace),str(HERE/"_mtp_driver.dao")],cwd=work,
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=diagnostics,
                                  text=True,encoding="utf-8") as proc:
                try:
                    quit_requested = False
                    for line in sys.stdin.buffer:
                        cmd = parse_frame(line)
                        if cmd[0] == "quit":
                            quit_requested = True
                            break
                        send_dao(proc,cmd)
                        handle_result(proc,diagnostics,cmd[0])
                    send_dao(proc,["quit"])
                    proc.stdin.close()
                    if proc.wait():
                        diagnostics.seek(0)
                        raise RuntimeError("Dao shutdown failed: "+diagnostics.read())
                    if quit_requested:
                        emit("ok")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()


if __name__ == "__main__":
    try:
        serve()
    except Exception as error:
        emit("error",str(error).encode("utf-8",errors="replace").hex())
        sys.exit(1)
