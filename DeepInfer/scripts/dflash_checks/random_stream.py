"""在相同绝对词位重生草稿，逐请求将两步抽签和回写行与标量 Philox 对照。"""
from contextlib import ExitStack
from hashlib import sha256

import torch

from target_sampling_checks.numerics import draw
from . import rounds


OPS = "deepinfer/model_executor/layers/tilelang_ops/"
FILES = [OPS + name for name in ("common.py", "fused_sample.py", "cuda/fused_sample.py", "cuda/random_sampling.py")]
TOKENS = (2, 5, 9, 14)
COUNT = 512
U64 = (1 << 64) - 1


def sample_batch(api, model, driver_seed, order, round_index, draw, seed_offset, stride):
    n = len(order)
    si = api._sampling_inputs
    t = lambda values: torch.tensor(values,dtype=torch.int32)
    seeds = [driver_seed[i] for i in order]
    # Start each verification after 0, 1, or 2 accepted drafts. Four rows exercise seed wrap.
    positions = [10 + 19*i + round_index for i in order]
    accepted = [i%3 for i in order]
    slots = [COUNT-i for i in order]
    kernel = si.SamplingKernelInputs(logits=si.LogitsTransformInputs(
        temperatures=torch.ones(n), top_ps=torch.ones(n), top_ks=t([-1]*n)),
        seq_seeds=torch.tensor(seeds,dtype=torch.uint64), sample_positions=t(positions))
    driver = si.MTPDriverInput(t(accepted), t([1]*n),
                               si.MTPSamplingInput(kernel_inputs=kernel,mtp_info_write_slots=t(slots)),None)
    scores = torch.full((2*n,16),-128.,dtype=torch.bfloat16)
    scores[:,list(TOKENS)] = 0.
    out = model.output_gpu.narrow(n)
    host = model.output_cpu.narrow(n)
    assert model.sample_drafts(scores,driver,out=out,host_out=host) is out
    expected = []
    for pos, offset, seed in zip(positions,accepted,seeds,strict=True):
        row = []
        for step in (1,2):
            key = (seed + seed_offset) & U64
            sub = 3*(pos + offset + step*stride)
            # Four equiprobable words, each with mass 2^29 in the 31-bit unit.
            row.append(TOKENS[draw(key, sub, 1<<31, 32) // (1<<29)])
        expected.append(row)
    assert out.token_ids.tolist()==host.token_ids.tolist()==expected
    pool = model.mtp_info_pool
    rows = torch.tensor(slots)[:,None]*2 + torch.tensor([0,1])
    assert pool.token_ids[rows].tolist()==expected
    probs = pool.logprobs[rows].exp()
    if model.force_topk:
        assert torch.equal(pool.logprobs_index[rows].long(), torch.tensor(TOKENS).expand(n,2,4))
        assert torch.equal(probs,torch.full_like(probs,.25))
    else:
        expected_probs = torch.zeros_like(probs)
        expected_probs[:,:,list(TOKENS)] = .25
        assert torch.equal(probs, expected_probs)
    return out.token_ids.clone()


def run(api):
    seeds = [0, 1<<63, U64, U64-1000000006] + [i*257 for i in range(4,COUNT)]
    order = list(range(COUNT))
    records = {}
    for force in (0,4):
        with ExitStack() as stack:
            m, _, ref, _ = rounds.direct_fixture(api,stack,cap=COUNT,force=force,confidence=False)
            m.allocate_decode_buffers()
            pool = m.mtp_info_pool
            untouched = pool.token_ids[:2].clone()
            def sample(ordered, index):
                return sample_batch(api,m,seeds,ordered,index,draw,ref._MTP_SEED_OFFSET,ref.DRAFT_POS_HASH_MUL)
            a = sample(order,0)
            b = sample(order,1)
            assert torch.equal(sample(order[::-1],1).flip(0),b)
            assert torch.equal(pool.token_ids[:2],untouched)
            changed = int((a[:,1]!=b[:,0]).sum())
            assert 0 < changed < COUNT
            records["dense" if not force else "top4"] = dict(
                requests=COUNT, changed_at_same_absolute_position=changed, same=COUNT-changed,
                seeds_first4=seeds[:4], round_a_first4=a[:4].tolist(), round_b_first4=b[:4].tolist(),
                round_a_sha256=sha256(a.numpy().astype("<i4").tobytes()).hexdigest(),
                round_b_sha256=sha256(b.numpy().astype("<i4").tobytes()).hexdigest(),
                reversed_batch_preserved=True, slot0_preserved=True)
    assert records["dense"] == records["top4"]
    return records
