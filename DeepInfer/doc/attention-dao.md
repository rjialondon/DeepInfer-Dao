# V4 attention, sparse index selection and experts on Xianglu

The original Python entry points in `deepinfer.model_executor.models.v4_modules.attn` now send attention control flow to `attn.dao`. This includes main-model prefill and decode, as well as DFlash main-cache updates and draft attention. PyTorch holds the tensors, weights and cache storage. Device kernels and collectives still use the configured backend. Set `DEEPINFER_DAO_FURNACE` to the absolute path of the published Xianglu executable before starting the workers. The Python package installs the Dao driver and module next to their host. [Runtime download and checksums](scheduler-dao.md#get-the-runtime)

## Pipe deadlines for attention and manifold-constrained hyper-connections (mHC)

Set `DEEPINFER_DAO_ATTN_TIMEOUT_MS` or `DEEPINFER_DAO_HC_TIMEOUT_MS` before opening a session. Each defaults to 120000 milliseconds and accepts integers from 1 to 2147483647. A frame write and a frame read each get a fresh deadline. The first read includes driver startup. Partial frames share the same deadline. Time spent inside a Python callback is separate.

On timeout the caller receives `TimeoutError` and the host discards that session. The next call opens a new session. Completed callbacks may have changed caller-owned state, so the host never replays them automatically.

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

## Sparse index selection

The original `MQA` Python methods in `v4_modules/index_attn.py` run their selection and cache logic through `index_attn.dao`. Attention and the indexer use separate Dao processes so that attention can call the indexer inside its own forward pass. The indexer supplies physical slots to the same attention backend. Its Python host loads the adjacent attention host and its own driver from the installed package.

The index regression compares four combinations of original and Dao attention and indexer through `DeepseekDecoderLayer.forward`. It tests prefill and decode, packed FP4 cache bytes, candidate restrictions and recovery after a failed query chunk. The CPU fixtures use the DeepGEMM and FlashMLA numerical references from the public baseline. The original page-table reference tries to gather a negative padding index before masking it. The fixture uses a safe index for padding, restores the mask and tests the original reference separately. Sorting on accelerators, their page-table kernels and performance require a target device.

From the repository root, use source trees for the original public release and the attention-only predecessor. The following commands create both under a temporary directory.

```sh
work=$(mktemp -d)
mkdir -p "$work/original" "$work/previous"
for pair in original:e52cbdd previous:8595a19; do
    git archive "${pair#*:}" DeepInfer/deepinfer DeepInfer/vendor/FlashMLA/tests/ref.py \
        DeepInfer/vendor/DeepGEMM/deep_gemm/utils/math.py DeepInfer/vendor/DeepGEMM/tests/test_attention.py |
        tar -x -C "$work/${pair%:*}"
done
python -I -B DeepInfer/scripts/check_index_attention.py --project DeepInfer \
    --original "$work/original/DeepInfer" --previous "$work/previous/DeepInfer" --report "$work/index.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --index-original "$work/original/DeepInfer" --index-previous "$work/previous/DeepInfer" \
    --report "$work/index-packaging.json"
```

## Mixture of experts

The decoder calls the original `DeepseekMoE` Python interface. Its expert routing, dispatch, computation and combination logic runs through `_mlp_driver.dao` and `mlp.dao`. The expert host uses the adjacent attention transport with its own furnace process. PyTorch holds the weights and tensors. The configured backend still provides the device kernels and communication.

The CPU comparison exercises all 22 expert entry points. It runs the original decoder with all eight combinations of the original and Dao attention, indexer and expert layer. In a separate four-token test, changing one BF16 coefficient for physical expert 2 changes only output element `[2, 0]`. The test checks the route and every output element against an independent per-token calculation. Two Gloo ranks also exchange real CPU tensors and compare the returned contributions against the DeepEP reference, including a rank with no local routes.

Use two temporary DeepInfer trees for this check. Set `original` to the `DeepInfer/` directory from `e52cbdd` and `previous` to the one from `732326d`. Both need the numerical reference files from their own revision. The workflow lists the exact paths and commands for extracting only those files. Set `work` to a writable temporary directory. [Reference files and CPU workflow](../../.github/workflows/mlp-dao.yml)

```sh
python -I -B DeepInfer/scripts/check_mlp.py --project DeepInfer \
    --original "$original" --previous "$previous" --report "$work/mlp.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --mlp-original "$original" --mlp-previous "$previous" --report "$work/packaging.json"
```

The second command builds a wheel from the source distribution, moves the installed package and repeats the same comparison. Both checks use controlled weights and CPU numerical references. Full-model accuracy, device kernels and multi-accelerator throughput require separate measurements.
