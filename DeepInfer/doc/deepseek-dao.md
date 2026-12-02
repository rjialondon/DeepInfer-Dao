# DeepSeek model execution on Xianglu

The model registry and ModelRunner load the existing `DeepseekModel` and `DeepseekForCausalLM` interfaces. Dao controls layer selection, the forward pass through those layers, weight loading, speculative sampling and expert-load callbacks. The host retains PyTorch tensors, module identity, parameter storage and context-manager lifetimes. It runs a dedicated DeepSeek driver using the ModelRunner transport. The decoder layers, attention, experts, sampling kernels and communication backends perform their respective operations. [Runtime installation](scheduler-dao.md#get-the-runtime)

## What the CPU regression exercises

- **Checkpoint loading.** The test writes an indexed two-shard BF16 checkpoint to a temporary directory. It reads text weights and loads a small vision-language model through the ModelRunner registry. Changing just row 2 in one shard moves its embedding from `[8,9,10,11]` to `[24,25,26,27]`. Its first output-head dot product moves from 366 to 974. The other shard and other input rows are checked independently. This fixture uses an empty decoder stack and a small vision encoder. A separate test runs a two-layer backbone.
- **Two requests through the model.** The test switches the batch order between decode steps. It records the physical slots where the main model writes and the drafter reads, the accepted drafts and the token history for each request. After the row swap, draft slots 35 and 20 contain tokens 11 and 5. Changing only the first request’s prompt changes the second of these values to 6. The test also suppresses a main-cache write to check that the next draft read detects the missing data. Eight combinations select the original or Dao versions of the execution pair (Worker and ModelRunner), the DeepSeek model and the sampling pair (DFlash and target sampling).
- **Two-rank communication.** Separate local Gloo groups exercise expert-load reduction and mirrored prefill. The latter checks BF16 slices, padding, wait order and reconstruction on each rank.

The Worker, ModelRunner and DFlash regressions retain fixed original DeepSeek methods for their isolated fixtures. The DeepSeek regression exercises the integrated model. Production kernels, full-weight model quality, accelerator graph capture and multi-device throughput need separate validation.

The `hf_weights` and `hf_names` sections of the DeepSeek report exercise the installed Hugging Face entry points. The reference arm reads the original Python modules from the baseline. The installed arm reads the adjacent Dao modules from the checkout or relocated wheel. Among the checks are the observable result of changing one embedding row, missing and damaged shards, and resolving a prefixed index entry against its unprefixed BF16 tensor header. Decimal layer IDs follow the Unicode and integer-conversion rules of the active Python interpreter.

The `hf_loading` comparison uses the same installed name mapper and weight reader on both sides. It switches the checkpoint validator between the sealed Python implementation and the installed Dao module. The model fixture compares shard checks, tied storage, shape and dtype failures, and loading a repaired checkpoint. To run this comparison alone, use `python -I -B DeepInfer/scripts/deepseek_checks/weights.py --loading --project DeepInfer --original "$work/DeepInfer" --report "$work/loading.json"` after extracting the reference files as shown below.

The `yoco` section of the decoder report compares the original and installed prefill workflows. It checks which query rows are retained, the hidden states and residuals passed to the next layer, and the results in compact, masked and uncompressed modes. PyTorch continues to own the tensors and their storage.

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

## Main and DFlash decoder layers

The DeepSeek backbone and DFlash both import their decoder classes from `deepinfer.model_executor.models.decoder_layer`. Dao controls attention and expert calls, residual updates, Engram callbacks and the order of main-cache writes and draft reads. PyTorch owns the modules, tensors and cached state.

The CPU regression runs eight main-model combinations and eight draft-model combinations. Each selects a caller, decoder and lower components independently from the original checkout or the Dao delivery. Two Gloo processes exercise mirrored BF16 prefill and check residuals and gather order on each rank. Earlier component regressions still use the fixed original decoder as their caller. The isolated Worker and ModelRunner fixtures likewise use the original decoder dependency. Their installation checks verify its reference signature separately from the decoder packaged in the wheel.

A separate two-request Worker test follows one cache write through to the next target sample. After the main model writes tokens 3 and 9 to physical slots 18 and 33, the test changes slot 18 to carry token 4. The first request’s draft changes from `[5,7]` to `[6,8]`. When the requests exchange rows, its accepted draft count falls from one to zero and its output changes from 6 to 5. The other request still produces 12. The test covers immediate and deferred result delivery. The attention and expert kernels in this Worker fixture use small CPU operations. The component matrices exercise the separate V4 attention and expert paths. Full-weight inference and accelerator kernels require separate validation.

Use the same CPU dependencies and Xianglu setup as above. Run from the repository root in Bash. The packaging command builds a wheel from the source distribution and repeats the comparison after moving the installation. [Decoder regression workflow](../../.github/workflows/decoder-layer-dao.yml)

```bash
work=$(mktemp -d)
python -I -B DeepInfer/scripts/check_decoder_layer.py --list-sources > "$work/references"
refs=()
while IFS= read -r path; do refs+=("DeepInfer/$path"); done < "$work/references"
git archive e52cbddcc2450e04804bb551eaa28ef675ab6871 "${refs[@]}" | tar -x -C "$work"
python -I -B DeepInfer/scripts/check_decoder_layer.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/decoder-layer.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --decoder-layer-original "$work/DeepInfer" --decoder-layer-checkout "$work/decoder-layer.json" \
    --report "$work/packaging.json"
```
