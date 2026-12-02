# DeepSeek model execution on Xianglu

The model registry and ModelRunner load the existing `DeepseekModel` and `DeepseekForCausalLM` interfaces. Dao controls layer selection, the forward pass through those layers, weight loading, speculative sampling and expert-load callbacks. The host retains PyTorch tensors, module identity, parameter storage and context-manager lifetimes. It runs a dedicated DeepSeek driver using the ModelRunner transport. The decoder layers, attention, experts, sampling kernels and communication backends perform their respective operations. [Runtime installation](scheduler-dao.md#get-the-runtime)

## What the CPU regression exercises

- **Checkpoint loading.** The test writes an indexed two-shard BF16 checkpoint to a temporary directory. It reads text weights and loads a small vision-language model through the ModelRunner registry. Changing just row 2 in one shard moves its embedding from `[8,9,10,11]` to `[24,25,26,27]`. Its first output-head dot product moves from 366 to 974. The other shard and other input rows are checked independently. This fixture uses an empty decoder stack and a small vision encoder. A separate test runs a two-layer backbone.
- **Two requests through the model.** The test switches the batch order between decode steps. It records the physical slots where the main model writes and the drafter reads, the accepted drafts and the token history for each request. After the row swap, draft slots 35 and 20 contain tokens 11 and 5. Changing only the first request’s prompt changes the second of these values to 6. The test also suppresses a main-cache write to check that the next draft read detects the missing data. Eight combinations select the original or Dao versions of the execution pair (Worker and ModelRunner), the DeepSeek model and the sampling pair (DFlash and target sampling).
- **Two-rank communication.** Separate local Gloo groups exercise expert-load reduction and mirrored prefill. The latter checks BF16 slices, padding, wait order and reconstruction on each rank.

The Worker, ModelRunner and DFlash regressions retain fixed original DeepSeek methods for their isolated fixtures. The DeepSeek regression exercises the integrated model. Production kernels, full-weight model quality, accelerator graph capture and multi-device throughput need separate validation.

## Reproduce the checkout and installation runs

Use Bash from the repository root with the published Xianglu binary selected via `DEEPINFER_DAO_FURNACE`. The tests require Gloo-enabled CPU PyTorch, NumPy, safetensors, tokenizers, the Python development headers and a compatible C++20 compiler. The packaging step also needs setuptools and wheel. The workflow records the tested versions. [DeepSeek regression workflow](../../.github/workflows/deepseek-dao.yml)

```bash
work=$(mktemp -d)
python -I -B DeepInfer/scripts/check_deepseek.py --list-sources > "$work/references"
refs=()
while IFS= read -r path; do refs+=("DeepInfer/$path"); done < "$work/references"
git archive e52cbddcc2450e04804bb551eaa28ef675ab6871 "${refs[@]}" | tar -x -C "$work"
python -I -B DeepInfer/scripts/check_deepseek.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/deepseek.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --deepseek-original "$work/DeepInfer" --report "$work/packaging.json"
```
