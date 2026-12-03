"""Exercise sampler_utils through the real prefill and speculative target sampling callers on CPU."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

LAYERS = Path("deepinfer/model_executor/layers")
SOURCE = {
    "sampler.py": "eeda8bd20f23a71b8bbb4845bc0eefe9e910c2292a5dbe7c8ddcb3402b266a61",
    "target_sampling.py": "89028dc14ac3a51ae757f146e47ae9571a6eb3f4f93578126ebf77a5695b6186",
    "sampler_utils.py": "d4a9007554ba77063df37157f7116342b298f53d1ff7e0ecf2326c473cfad9ad",
}
ENTRIES = ("get_logits", "prepare_top_info", "split_prompt_logprobs",
           "_compute_prompt_logprobs_chunk", "compute_prompt_logprobs", "process_sampling")
PRODUCT = ("sampler_utils.py", "_sampler_utils_runtime.py", "_sampler_utils_driver.dao", "sampler_utils.dao")


def exercise(api, prefill, numerics, torch):
    # prefill.run enters Sampler.forward, including returned post functions. Its
    # independent scalar oracle checks both sides of the 8,192-row boundary.
    results = {"prefill": prefill.run(api)}
    with torch.inference_mode(), api._cpu_storage(), numerics.patches(api):
        for label, options in {
            "dense": dict(force=0, seed=1),
            "changed_seed": dict(force=0, seed=2),
            "draft_topk": dict(force=8, golden=True),
            "draft_outside_topk": dict(force=8, golden=True, outside=True),
        }.items():
            results[label] = numerics.one(api, spec=True, **options)
    assert results["dense"]["output"]["last_valid_offset"] == [1, 0]
    assert results["changed_seed"]["output"]["last_valid_offset"] == [2, 0]
    assert results["draft_topk"] != results["draft_outside_topk"]
    return results


def observe(caller, helpers, original, work, furnace):
    import torch
    from check_attention import launcher
    from target_sampling_checks import loader, numerics, prefill

    work.mkdir()
    executable, log = launcher(work, furnace)
    calls, wire = Counter(), Counter()
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, DEEPINFER_DAO_FURNACE=str(executable)))
        api = stack.enter_context(loader.loaded(caller, original, sampler_utils_project=helpers))
        utils = api._sampler_utils
        paths = {"target_sampling": Path(api.__file__).resolve(), "helpers": Path(utils.__file__).resolve(),
                 "sampler": Path(api._sampler.__file__).resolve()}
        assert paths == {"target_sampling": caller/LAYERS/"target_sampling.py", "helpers": helpers/LAYERS/"sampler_utils.py",
                         "sampler": caller/LAYERS/"sampler.py"}
        for name in ("get_logits", "compute_prompt_logprobs", "prepare_top_info", "process_sampling", "split_prompt_logprobs"):
            assert getattr(api, name) is getattr(utils, name), name
        expected_drivers = set()
        for module, root, stem in ((api, caller, "target_sampling"), (utils, helpers, "sampler_utils")):
            host = sys.modules.get(loader.PACKAGE + "._" + stem + "_runtime")
            if root == original:
                assert host is None and not hasattr(module, "_dao_invoke")
                continue
            assert module._dao_invoke is host.invoke
            host_path = Path(host.__file__).resolve()
            driver = Path(host._host._DRIVER).resolve()
            assert host_path == root/LAYERS/("_" + stem + "_runtime.py")
            assert driver == root/LAYERS/("_" + stem + "_driver.dao")
            assert driver.is_file() and (root/LAYERS/(stem + ".dao")).is_file()
            paths[stem + "_driver"] = driver
            expected_drivers.add(str(driver))
            if stem == "sampler_utils":
                assert Path(host._transport.__file__).resolve() == root/"deepinfer/model_executor/eplb/_policy_runtime.py"
                assert Path(host._host.__file__).resolve() == root/loader.SHARED
                stack.callback(host._host._close_sessions)
                def count(namespace, name, arguments):
                    wire[name] += 1
                    return host.invoke(namespace, name, arguments)
                stack.enter_context(patch.object(utils, "_dao_invoke", count))

        codes = {getattr(utils, name).__code__: name for name in ENTRIES}
        codes[api._sampler.Sampler.forward.__code__] = "Sampler.forward"
        codes[api.TargetSampling.sample.__code__] = "TargetSampling.sample"
        def profile(frame, event, arg):
            if event == "call" and frame.f_code in codes:
                calls[codes[frame.f_code]] += 1
        previous = sys.getprofile()
        try:
            sys.setprofile(profile)
            observations = exercise(api, prefill, numerics, torch)
        finally:
            sys.setprofile(previous)
        assert set(calls) == set(codes.values()), calls
        if helpers != original:
            assert wire == {name: calls[name] for name in ENTRIES}, (wire, calls)
    starts = Counter()
    if log.exists():
        for row in log.read_text().splitlines():
            args, rank = json.loads(row)
            assert len(args) == 1 and rank is None, (args, rank)
            starts[args[0]] += 1
    assert set(starts) == expected_drivers, (starts, expected_drivers)
    return observations, dict(calls), {"module_paths": {k:str(v) for k,v in paths.items()},
                                       "driver_starts": dict(starts), "helper_dao_calls": dict(wire)}


def check(project, original, work):
    import torch
    from check_attention import digest, sha
    for name, expected in SOURCE.items():
        assert sha(original/LAYERS/name) == expected, name
    assert sha(project/LAYERS/"sampler.py") == SOURCE["sampler.py"]
    furnace = Path(shutil.which(os.environ["DEEPINFER_DAO_FURNACE"])).resolve()
    torch.set_num_threads(1)
    runs = {}
    baseline = None
    for label, caller, helpers in (("sealed", original, original), ("previous_helpers", project, original),
                                   ("delivered", project, project)):
        results, counts, execution = observe(caller, helpers, original, work/label, furnace)
        if baseline is None:
            baseline = results, counts
        assert results == baseline[0] and counts == baseline[1], label
        runs[label] = {"observations_sha256": digest(results), "entry_calls": counts, **execution}
    return {"verification_ok": True, "observations": baseline[0], "execution": runs,
            "source_sha256": SOURCE, "furnace_sha256": sha(furnace),
            "runtime_sha256": {name: sha(project/LAYERS/name) for name in PRODUCT},
            "python": sys.version.split()[0], "torch": str(torch.__version__)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True, help="checkout or relocated wheel installation root")
    p.add_argument("--original", type=Path, required=True, help="sealed DeepInfer e52cbdd source tree")
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--checks", type=Path, default=Path(__file__).resolve().parent,
                   help="public scripts directory containing the CPU reference fixtures")
    args = p.parse_args()
    sys.path.insert(0, str(args.checks.resolve()))
    with tempfile.TemporaryDirectory(prefix="deepinfer-sampler-utils-callers-") as temp:
        result = check(args.project.resolve(), args.original.resolve(), Path(temp))
    args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
