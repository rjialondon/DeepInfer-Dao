"""Compare Sampler through DeepSeek.sample and three target-to-DFlash rounds on CPU."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

LAYERS = Path("deepinfer/model_executor/layers")
MODELS = Path("deepinfer/model_executor/models")
FILES = {"sampler": LAYERS/"sampler.py", "target": LAYERS/"target_sampling.py",
         "helpers": LAYERS/"sampler_utils.py", "draft": MODELS/"mtp/dflash.py"}
EXPECTED = {
    "sampler":"eeda8bd20f23a71b8bbb4845bc0eefe9e910c2292a5dbe7c8ddcb3402b266a61",
    "target":"89028dc14ac3a51ae757f146e47ae9571a6eb3f4f93578126ebf77a5695b6186",
    "helpers":"d4a9007554ba77063df37157f7116342b298f53d1ff7e0ecf2326c473cfad9ad",
    "draft":"7d97d4ff6d80fa540d8eb4be902bed358427e15b2606a43b3973e9db458c5894",
}
DEEPSEEK = str(MODELS/"deepseek.py")
DEEPSEEK_SHA = "b1494ff99d4dbe207ca4958375a3324b162a4d7273efadb61b65848ddc32be87"


def deepseek_routes(api):
    """Use the original production caller. On follower rows only the downstream draft is observed."""
    import torch
    from target_sampling_checks import rounds

    ns = {"Movable": api._target.Movable, "eplb": SimpleNamespace(current=lambda: None)}
    rounds.definitions(api._sealed_root, DEEPSEEK, ["sample"], ns, "DeepseekForCausalLM")
    embedding = torch.eye(4)
    rows = torch.tensor([0, 2], dtype=torch.int32)
    batches = {}
    for label, prompt, nextn in (("prefill", True, 2), ("decode_disabled", False, 0),
                                 ("decode_follower", False, 2)):
        drafts = []
        cache = object()
        metadata = SimpleNamespace(is_prompt=prompt, num_reqs=2)
        def decode(*, main_input_metadata, nextn_kv_caches, decode_input):
            assert main_input_metadata is metadata and nextn_kv_caches is cache
            assert decode_input.first_token_positions is rows and decode_input.driver is None
            drafts.append(decode_input.first_token_positions.tolist())
            return None

        with api._cpu_storage(), patch.object(api._sampler.envs, "DEEPINFER_USE_NEXTN_DECODE", nextn):
            sampler = api._sampler.Sampler(4, 2)
            owner = SimpleNamespace(sampler=sampler, lm_head=SimpleNamespace(weight=embedding),
                                    MTP_module=SimpleNamespace(mtp_info_pool=object(),decode_forward=decode))
            moved = api._target.Movable(SimpleNamespace(hidden_states=torch.arange(8).reshape(2,4)))
            inputs = SimpleNamespace(driver=None,decode=SimpleNamespace(mtp_first_token_positions=rows))
            out = ns["sample"](owner,moved,inputs,metadata,kv_caches=cache)
            assert not moved and out.predict_token_ids_gpu is None and out.post_funcs == []
            assert drafts == ([[0,2]] if label=="decode_follower" else [])
            batches[label] = {"draft_rows":drafts, "model_output_consumed":not bool(moved),
                              "predicted_token_ids":out.predict_token_ids_gpu}
    return batches


def exercise(api):
    from dflash_checks import rounds

    helper = api._target._sampler_utils
    original_fixture = rounds.draft_fixture
    def with_selected_logits(draft, ref, pool, embedding, env, stack):
        model = original_fixture(draft, ref, pool, embedding, env, stack)
        # The old fixture binds a sealed get_logits for standalone DFlash tests.
        # Exercise the selected Python import on both callers, retaining its CPU GEMM leaf.
        stack.enter_context(patch.object(helper, "bf16_gemm_nt", env["bf16_gemm_nt"]))
        stack.enter_context(patch.object(draft, "get_logits", helper.get_logits))
        stack.enter_context(patch.object(draft._target, "get_logits", helper.get_logits))
        return model

    with patch.object(rounds, "draft_fixture", with_selected_logits):
        baseline = rounds.handoff(api)
        changed = rounds.handoff(api, second_round_golden=11)
    assert [r["final"] for r in baseline] == [[4,0],[6,2],[9,8]]
    assert [r["final"] for r in changed] == [[4,0],[11,2],[9,7]]
    assert changed[0] == baseline[0]
    assert baseline[1]["offsets"] == [1,0] and changed[1]["offsets"] == [0,0]
    assert baseline[1]["next_pool"][2] == [7,9] and changed[1]["next_pool"][2] == [12,14]
    return {"deepseek_routes": deepseek_routes(api), "handoff": baseline, "changed_second_golden": changed}


def observe(original, roots, work, furnace):
    from check_attention import launcher
    from dflash_checks import loader

    work.mkdir()
    wrapper, log = launcher(work, furnace)
    calls = {role: Counter() for role in roots}
    expected_starts = set()
    module_paths = {}
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ,DEEPINFER_DAO_FURNACE=str(wrapper)))
        # Project selects shared fixture dependencies. The four production modules have explicit roots.
        api = stack.enter_context(loader.loaded(roots["draft"],original,dflash_project=roots["draft"],
            target_project=roots["target"],sampler_project=roots["sampler"],sampler_utils_project=roots["helpers"]))
        modules = {"sampler":api._sampler, "draft":api, "helpers":api._target._sampler_utils, "target":api._target}
        assert api._sampler.TargetSampling is api._target.TargetSampling
        assert api.get_logits is modules["helpers"].get_logits and api._target.get_logits is api.get_logits
        for role, module in modules.items():
            relative = FILES[role]
            path = roots[role] / relative
            assert Path(module.__file__).resolve() == path
            module_paths[role] = str(path)
            if roots[role] == original:
                assert not hasattr(module,"_dao_invoke")
                continue
            host = sys.modules[module.__package__+"._"+relative.stem+"_runtime"]
            assert module._dao_invoke is host.invoke
            assert Path(host.__file__).resolve() == path.with_name("_"+relative.stem+"_runtime.py")
            transport = host._transport._host if role=="sampler" else host._host
            driver = path.with_name("_"+relative.stem+"_driver.dao")
            assert Path(transport._DRIVER).resolve() == driver
            assert driver.is_file() and path.with_suffix(".dao").is_file()
            expected_starts.add(str(driver))
            stack.callback(transport._close_sessions)
            def count(namespace,name,arguments,*,invoke=host.invoke,counter=calls[role]):
                counter[name] += 1
                return invoke(namespace,name,arguments)
            stack.enter_context(patch.object(module,"_dao_invoke",count))

        values = exercise(api)
    starts = Counter()
    if log.exists():
        for line in log.read_text().splitlines():
            args, rank = json.loads(line)
            assert len(args)==1 and rank is None
            starts[args[0]] += 1
    assert starts.keys() == expected_starts, (starts,expected_starts)
    for role, root in roots.items():
        assert bool(calls[role]) == (root != original), (role,calls)
    if roots["sampler"] != original:
        assert calls["sampler"] == {"Sampler.__init__":5, "Sampler.forward":9}, calls["sampler"]
    if roots["helpers"] != original:
        assert {"get_logits","prepare_top_info","process_sampling"} <= calls["helpers"].keys()
    if roots["draft"] != original:
        assert {"DFlash.decode_forward","DFlash.sample_drafts"} <= calls["draft"].keys()
    return values, {"module_paths":module_paths, "dao_calls":calls, "driver_starts":starts}


def check(project, original, work):
    from check_attention import digest, sha
    import torch

    torch.set_num_threads(1)
    furnace = shutil.which(os.environ.get("DEEPINFER_DAO_FURNACE",""))
    if not furnace:
        raise ValueError("Set DEEPINFER_DAO_FURNACE to the published furnace")
    assert sha(original/DEEPSEEK)==DEEPSEEK_SHA
    assert {key:sha(original/path) for key,path in FILES.items()} == EXPECTED
    combinations = {"sealed": (), "coordinator_only": ("sampler",),
                    "previous_stack": ("target","helpers","draft"), "delivered": tuple(FILES)}
    baseline = None
    execution = {}
    for label, active in combinations.items():
        roots = {key: project if key in active else original for key in FILES}
        results, metadata = observe(original, roots, work/label, Path(furnace).resolve())
        if baseline is None:
            baseline = results
        assert results == baseline, label
        execution[label] = dict(metadata, observations_sha256=digest(results))
    product = FILES["sampler"]
    resources = [product, product.with_suffix(".dao"), product.with_name("_sampler_runtime.py"),
                 product.with_name("_sampler_driver.dao")]
    return {"verification_ok": True, "observations_sha256":digest(baseline),"observations":baseline,
            "execution":execution, "source_sha256":{**EXPECTED,"DeepseekForCausalLM.sample_source":DEEPSEEK_SHA},
            "runtime_sha256":{str(path):sha(project/path) for path in resources},
            "furnace_sha256":sha(Path(furnace)), "python":sys.version.split()[0], "torch":str(torch.__version__)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--original",required=True,type=Path)
    parser.add_argument("--report",required=True,type=Path)
    parser.add_argument("--checks",type=Path,default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    sys.path.insert(0,str(args.checks.resolve()))
    with tempfile.TemporaryDirectory(prefix="deepinfer-sampler-callers-") as work:
        report=check(args.project.resolve(),args.original.resolve(),Path(work))
    args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
