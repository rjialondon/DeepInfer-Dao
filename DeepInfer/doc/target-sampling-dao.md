# Target sampling and DFlash on Xianglu

The sampler coordinator runs `Sampler.forward` in Dao and calls `TargetSampling` at its existing Python import path. The Dao module controls prefill and decode, buffer reuse, speculative verification and the two callbacks that finish processing results on the host. Logits, token tensors and their storage stay in PyTorch. Sampling kernels and collectives still use the configured backend. The Python package includes the target sampling module, driver and host, and the adjacent V4 transport they use. Set `DEEPINFER_DAO_FURNACE` to the published runtime for your platform. [Runtime setup](scheduler-dao.md#get-the-runtime)

## Reproduce the CPU comparison

From the repository root, use an environment with CPU PyTorch, NumPy, Gloo, setuptools, wheel, a C++20 compiler and Python development headers. Extract the original source and its references into a temporary directory. The commands below exercise the checkout and a relocated installation built from the source distribution.

```sh
work=$(mktemp -d)
git archive e52cbddcc2450e04804bb551eaa28ef675ab6871 DeepInfer/csrc DeepInfer/deepinfer |
    tar -x -C "$work"
python -I -B DeepInfer/scripts/check_target_sampling.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/sampling.json"
python -I -B DeepInfer/scripts/check_sampler_utils_callers.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/sampler-utils.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --sampling-original "$work/DeepInfer" --report "$work/packaging.json"
```

The test feeds two requests through three decode rounds and checks the sampled tokens, accepted draft offsets and values read back from the draft pool. Changing one request's golden token changes its draft in the next round, even after the two requests switch rows. A separate check compares the tokens and offsets received by a second Gloo process. Prefill cases exercise structured masks, EOS suppression and deferred processing of prompt log probabilities across the 8,192-row chunk boundary.

Native fixtures compile the original C++ input preparation against each version of the sequence header. They pass its read-only Python bindings to both versions of target sampling. The four combinations compare ordinary and compact prefill, two-request decode and rejected inputs. For the relocated wheel, the check builds native inputs from the corresponding source distribution and uses the installed sequence and sampling drivers. [Regression workflow](../../.github/workflows/target-sampling-dao.yml)

For a fixed-seed, token-by-token comparison, both implementations must use the same draw rule. With equal probabilities on tokens 0 and 1, seed 6 and position 0, the upstream distribution reference draws token 1. The CPU replay of the CUDA fixed-point draw selects token 0. The report records both. Hardware RNG, device-side sampling kernels, CUDA graph capture and end-to-end model quality require validation on the target system.

## Prompt probabilities and candidate selection

The six `sampler_utils` helpers now run through the same Python interfaces from their adjacent Dao module. They select between the full vocabulary and the top-k candidate space, remap draft candidates, split prompt work into chunks, and return per-request results. Tensor storage, GEMM, selection and fused sampling use the configured backend. The helper transport accepts a per-frame deadline in milliseconds via `DEEPINFER_DAO_SAMPLER_UTILS_TIMEOUT_MS`, with a default of 120,000 ms.

The CPU caller test runs the original and delivered sampler on identical inputs. A batch of 8,193 rows produces chunks of 8,192 and 1. The three requests receive 8,192 rows, `None`, and one row. Changing only the seed in a speculative decoding case moves the first request's last valid offset from 1 to 2 while the second remains at 0. The test compares the six helpers in both the checkout and the relocated wheel.

## Request sampling parameters

`deepinfer.sampling_params.SamplingParams` keeps its public constructor, seed conversion, validation and representation at the original import path. The Dao module applies normalization after validation. At temperature zero it resets top-p to 1 and top-k to -1. A temperature exactly equal to `1e-5` preserves the supplied top-p and top-k. For a supplied integer seed the original API uses its low 64 bits. With no seed, the caller's Python random generator supplies 64 bits.

To compare actual request admission and CPU scheduling with the original implementation, extract `DeepInfer/csrc` and `DeepInfer/deepinfer` from the pinned baseline, as above. Run the checkout and the relocated installation with a C++20 compiler and CPU PyTorch.

```sh
python -I -B DeepInfer/scripts/check_sampling_params_callers.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/sampling-params.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --sampling-params-original "$work/DeepInfer" --report "$work/params-package.json"
```

## Sampler coordination

The coordinator invokes target sampling first and returns its output immediately for prefill or when speculative decoding is disabled. During decoding it passes the verified context to DFlash and attaches the draft token IDs, confidence scores and a view of the shared CPU output buffer. Both the target and draft components keep their original interfaces. The coordinator uses the same per-frame timeout setting as the sampling helpers.

## DFlash draft generation

The sampler calls the existing DFlash interface. The Dao module controls cache updates, draft generation, confidence calculation and writes to the draft pool. PyTorch holds the weights, tensors, and output buffers. The DFlash host uses the shared V4 transport and starts its own driver.

The regression pairs both versions of DFlash with both versions of target sampling. A two-layer model generates two drafts per request. With the next target logits fixed, changing only the first request's input token from 2 to 5 changes its first draft from 12 to 13. The next target pass accepts zero of its drafts instead of two. The second request still accepts one draft and returns token 14. The target-only regression above keeps its controlled draft provider pinned to the original revision.

With the CPU environment described above, run the following in Bash from the repository root. The reference list includes only the files used by this comparison. The packaging command repeats the DFlash and coordinator comparisons from a relocated wheel built from the source distribution.

```bash
work=$(mktemp -d)
python -I -B DeepInfer/scripts/check_dflash.py --list-sources > "$work/references"
refs=()
while IFS= read -r path; do refs+=("DeepInfer/$path"); done < "$work/references"
git archive e52cbddcc2450e04804bb551eaa28ef675ab6871 "${refs[@]}" | tar -x -C "$work"
python -I -B DeepInfer/scripts/check_dflash.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/dflash.json"
python -I -B DeepInfer/scripts/check_sampler_callers.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/sampler-coordinator.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --dflash-original "$work/DeepInfer" --report "$work/packaging.json"
```

The tests also record cache writes, generator consumption, errors and retries, seeded draws and two-rank Gloo communication. CPU replay uses controlled weights and numerical reference kernels. Production kernels, accelerator graph capture, full-model acceptance rates and throughput require separate measurements. [DFlash regression workflow](../../.github/workflows/dflash-dao.yml)

## Offline tokenizer policy

`deepinfer/hugging_face/tokenizer.dao` selects the tokenizer class and validates the release vocabulary.
The public `get_hf_tokenizer` entry still accepts a local checkpoint path, positional arguments and
the original revision options. The checkpoint's local class mapping keeps its original priority.
Transformers loads the class and performs encoding and decoding. In native mode the loaded tokenizer
keeps its original settings. In release mode the policy checks all 21 prospective span IDs before
changing BOS or PAD and registering missing tokens. It then encodes the empty string and verifies each ID.

The Python adapter keeps the vocabulary and tokenizer in the calling process. Each entry uses a fresh
Xianglu process and closes it on return or exception. `DEEPINFER_DAO_TOKENIZER_TIMEOUT_MS` defaults to
120000 per pipe read or write. It does not interrupt Python callbacks or checkpoint I/O.

Run the following from `DeepInfer/` with the runtime configured, CPU PyTorch, Transformers 4.50.0
and tokenizers 0.21.4. Set `original` to the extracted baseline's `DeepInfer/` directory and
`work` to a temporary directory. The test builds a 129,280-entry WordLevel vocabulary locally.
It runs the engine constructor through tokenizer setup and EOS selection, stopping before worker startup.
The local custom class is generated by the test. No model weights or external checkpoint are needed.

```sh
python -I -B scripts/check_tokenizer.py --project . --original "$original" --report "$work/normal.json"
python -I -B -O scripts/check_tokenizer.py --project . --original "$original" --report "$work/optimized.json"
python -I -B scripts/check_scheduler_package.py --root . --tokenizer-original "$original" --report "$work/installed.json"
```

## V4.1 image processor

The three public functions in `hugging_face/processor.py` delegate layout checks, required fields,
type and range rules, normalization constants and factory parameters to `processor.dao`. Python retains
JSON values and tensor objects. Each call closes its child on return or failure.
`DEEPINFER_DAO_PROCESSOR_TIMEOUT_MS` defaults to 120000 per pipe operation. It does not interrupt Python callbacks.

The CPU check runs the original model and worker methods in isolation. It stops before loading weights
or starting workers. It compares model constants, prompt expansion, decoded and resized PNG pixels,
tensor metadata and cached image prefixes. The separate two-shard weight fixture keeps the baseline
processor policy. GPU normalization, the vision encoder and inference require separate validation.

Add Pillow 12.1.1 to the CPU environment above. Use the same baseline and furnace.

```sh
python -I -B scripts/check_processor.py --project . --original "$original" --report "$work/processor.json"
python -I -B -O scripts/check_processor.py --project . --original "$original" --report "$work/processor-O.json"
python -I -B scripts/check_scheduler_package.py --root . --processor-original "$original" --report "$work/package.json"
```

## Arbitrary-resolution images

`deepinfer/ve/processor/image_processor.dao` plans patch-aligned layouts and token counts,
chooses between stretching and fitting, controls deferred image loading and the layout cache,
and specifies the order of tokens, RGB bytes and width/height pairs. Pillow, NumPy and Torch
operate on the original objects in Python. Ordinary bounded integer calculations run in Dao.
The adapter preserves Python floating-point operations, large integers and tensor arithmetic.
The pixel buffer stays on the calling side.

Sessions are local to the calling thread and nesting level. The default pipe timeout is 120000 ms
per read or write (`DEEPINFER_DAO_IMAGE_PROCESSOR_TIMEOUT_MS`). Idle sessions expire after 1500 ms
(`DEEPINFER_DAO_IMAGE_PROCESSOR_IDLE_MS`, set to zero to disable reuse). A timeout closes the
session. These limits do not interrupt Pillow or Torch calls.

Use a baseline containing `deepinfer/ve` and `examples/_prompts.py`. The image checks compare
geometry, cache identity, token arrays, pixel bytes, corrupt-image retries and two prompt builders.
The packaging command above runs both the image and HF factory checks in the relocated wheel.

```sh
python -I -B scripts/check_image_processor.py --project . --original "$original" --report "$work/anyres.json"
python -I -B -O scripts/check_image_processor.py --project . --original "$original" --report "$work/anyres-O.json"
```

## Text, image and cached segments

The HF factory creates an `MMProcessor`. Its Dao program builds the exact-type dispatch table,
seeds every output with an empty int32 token vector and routes segments in input order.
`text_processor.dao` requests a zero vector from the text length. `common.dao` removes the
image groups before flattening them, collects the remaining keys and concatenates the tensors
for each key along axis zero. Removing the image entries is observable even if concatenation fails.
Python retains the dataclass identities, callbacks and Torch operations.

The three programs share a transport adapter. Each nested call has an independent session.
`DEEPINFER_DAO_SEGMENT_TIMEOUT_MS` defaults to 120000 per pipe operation.
`DEEPINFER_DAO_SEGMENT_IDLE_MS` defaults to 1500 and accepts zero to disable reuse.
A failed call closes its session without replaying callbacks.

The HF processor commands above also run 16 routing, 15 text and 18 merge checks per mode.
They cover live changes to the dispatch table, empty inputs, generators, aliasing, errors,
autograd and reentrant calls. The model mapper and prompt expansion use local PNG images
with and without cached segments. Worker startup and device execution are outside this check.
