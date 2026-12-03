"""Compare HC through the decoder, DeepSeek output head and two-layer DFlash model."""
from collections import Counter
from pathlib import Path
import shutil
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

from attention_checks import decoder_reference
from check_attention import digest, sha, signatures
from deepseek_checks import backbone
from dflash_checks import forward
from . import construction, draft, loader


def draft_cases(decoder, hc, components):
    # The legacy DFlash fixture uses source HC classes even when it switches its lower
    # attention/expert layers. Select the actual imported classes for this comparison.
    fixture = forward.references(decoder._sealed_root)
    classes = SimpleNamespace(**(vars(fixture) | {"HCLayerMixin": hc.HCLayerMixin, "HCHead": hc.HCHead}))
    kernels = ("expand_to_mhc", "mhc_pre_apply_mix", "mhc_pre_big_fuse", "mhc_pre_norm_fn",
               "mhc_pre_split_mixes", "sinkhorn_normalize", "mhc_post", "mhc_head")
    with torch.inference_mode(), patch.object(forward, "references", return_value=classes), \
            patch.multiple(hc, **{name: getattr(fixture, name) for name in kernels}):
        return {mode: draft.chains(decoder, components, mode) for mode in ("shifted", "head")}


def compare(project, original):
    relative = Path(decoder_reference.HC_PATH)
    if sha(original / relative) != decoder_reference.HC_SHA256:
        raise ValueError("Unexpected original HC source")
    api = signatures(original / relative)
    assert len(api) == 12 and signatures(project / relative) == api
    resources = {name: sha(project / relative.parent / name) for name in
                 ("hc.py", "hc.dao", "_hc_runtime.py", "_hc_driver.dao")}
    torch.set_num_threads(1)
    traces = {}
    for label, callers, selected in (("original", original, original), ("previous", project, original),
                                     ("delivered", project, project)):
        with loader.loaded(callers, original, hc_project=selected) as decoder:
            hc = sys.modules[decoder_reference.HC_MODULE]
            assert Path(hc.__file__).resolve() == selected / relative
            assert decoder.DeepseekDecoderLayer.__base__ is decoder.DFlashDecoderLayer.__base__ is hc.HCLayerMixin
            for model in (decoder._deepseek, decoder._dflash):
                assert model.HCLayerMixin is hc.HCLayerMixin and model.HCHead is hc.HCHead
            invoke = getattr(hc, "_dao_invoke", None)
            assert (invoke is not None) == (label == "delivered")
            if invoke:
                host = sys.modules[hc.__package__ + "._hc_runtime"]
                assert Path(host.__file__).resolve() == selected / relative.parent / "_hc_runtime.py"
                assert Path(host._host.__file__).resolve() == selected / relative.parent / "_attn_runtime.py"
                assert host._host._DRIVER == selected / relative.parent / "_hc_driver.dao"
            calls, hits = Counter(), Counter()
            def profile(frame, event, arg):
                if event == "call":
                    if frame.f_code.co_filename == hc.__file__ and frame.f_code.co_qualname in api:
                        hits[frame.f_code.co_qualname] += 1
                    if invoke and frame.f_code is invoke.__code__ and frame.f_locals.get("namespace") is vars(hc):
                        calls[frame.f_locals["name"]] += 1
            previous = sys.getprofile()
            try:
                sys.setprofile(profile)
                groups = {"decoder": construction.run(decoder), "model": backbone.run(decoder._deepseek),
                          "draft": draft_cases(decoder, hc, callers)}
            finally:
                sys.setprofile(previous)
        # Mega uses a device kernel. The CPU decoder cases use the separate pre/post path.
        assert set(hits) == set(api) - {"HCLayerMixin._mega_mhc"}, hits
        if label == "delivered":
            assert calls == hits, (calls, hits)
        if label == "original":
            expected = groups
        elif groups != expected:
            different = [name for name in groups if groups[name] != expected[name]]
            raise AssertionError(f"HC observations differ for {label}: {different}")
        traces[label] = {"calls": dict(sorted(hits.items())), "dao_calls": dict(sorted(calls.items()))}
    return {"verification_ok": True, "source_sha256": sha(original / relative), "runtime_sha256": resources,
            "furnace_sha256": sha(Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"]))),
            "groups": {k: {"count": len(v), "digest": digest(v)} for k, v in expected.items()},
            "trace": traces, "observations": expected}
