# V4 attention on Xianglu

The original Python entry points in `deepinfer.model_executor.models.v4_modules.attn` now send attention control flow to `attn.dao`. This includes main-model prefill and decode, as well as DFlash main-cache updates and draft attention. PyTorch holds the tensors, weights and cache storage. Device kernels and collectives still use the configured backend. Set `DEEPINFER_DAO_FURNACE` to the absolute path of the published Xianglu executable before starting the workers. The Python package installs the Dao driver and module next to their host. [Runtime download and checksums](scheduler-dao.md#get-the-runtime)

## Reproduce the CPU comparison

From the repository root, use a Python environment with CPU PyTorch, NumPy and Gloo. The comparison runs the preceding public release and the delivered implementation with the same inputs. The original decoder and attention backend use the FlashMLA PyTorch reference for the two sparse attention kernels. The report includes per-case comparisons, invoked methods, furnace and driver fingerprints, cache contents and two-rank Gloo observations.

```sh
work=$(mktemp -d)
git archive 364df4ec7aa8316ce8bf3a26898c40383e9c3913 \
    DeepInfer/deepinfer DeepInfer/vendor/FlashMLA/tests/ref.py | tar -x -C "$work"
python -I -B DeepInfer/scripts/check_attention.py \
    --project DeepInfer --original "$work/DeepInfer" --report "$work/attention.json"
```

One decode test changes a stored scalar in the sliding-window KV cache. Only the first query can see the changed slot. The report compares the outputs of **both** queries before and after the edit. A separate test gathers different KV values from two CPU processes and checks the order, the writes to the main cache and the slots updated during draft decoding.

To check installation, run the following in the same shell with setuptools, wheel and a C++20 compiler available. The script builds a source distribution and wheel, moves the installed package, and repeats the comparison using its decoder, Python host and Dao resources.

```sh
python -I -B DeepInfer/scripts/check_scheduler_package.py \
    --root DeepInfer --attention-original "$work/DeepInfer" --report "$work/packaging.json"
```

These tests cover CPU tensors and controlled inputs. Production FP8 cache packing, device streams, accelerator kernels, full-weight model accuracy and throughput require the target CUDA or Ascend environment.
