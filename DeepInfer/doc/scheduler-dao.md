# Running the Dao scheduler, sequences, dynamic draft lengths and block management

The native `Scheduler` binding runs its scheduling decisions through Xianglu (香炉). Existing Python callers continue to use `Scheduler.schedule()` and `process_outputs()`. The same native requests now use Dao for sequence state, including cache accounting, in-flight lengths and sampling metadata. For dynamic speculative decoding, the same scheduler feeds sampler and forward timings into the Dao MTP estimator and uses its per-request draft lengths. The Python package supplies the drivers, their modules and the MTP host. Each native `BlockManager` uses its own Dao allocator for the `freelist` or `buddy` policy. Set `DEEPINFER_DAO_FURNACE` to the absolute path of the Xianglu executable before starting Python or worker processes. An installation that keeps the programs elsewhere may override `DEEPINFER_DAO_SCHEDULER_DRIVER` and `DEEPINFER_DAO_SEQUENCE_DRIVER` independently. Set `DEEPINFER_DAO_MTP_HOST` to override the path to `_mtp_host.py`. Keep `_mtp_driver.dao` and `mtp_varlen.dao` next to this host. The native extension starts it with `python3 -I -B` from the worker’s `PATH`.

Scheduler and sequence calls each allow 120 seconds per exchange. Set
`DEEPINFER_DAO_SCHEDULER_TIMEOUT_MS` or `DEEPINFER_DAO_SEQUENCE_TIMEOUT_MS`
to a positive integer in milliseconds (up to 2147483647) to override the
corresponding limit. Unset or empty values use the default. One deadline
covers sending a frame and receiving its entire reply, including the first
reply from a cold furnace. Partial reads and writes do not reset the clock.
Each host callback runs outside the timer and starts a new exchange on return.

On timeout the native caller receives `ETIMEDOUT` via `std::system_error`
and the affected session is discarded. The next call starts a new furnace.
Completed callbacks may already have changed host state. Check that state
before retrying a failed operation. The transport never replays it automatically.

Set `DEEPINFER_DAO_BLOCK_ALLOCATOR_DRIVER` to override the path to `_block_allocator_driver.dao`. Keep `block_allocator.dao` next to the driver. The allocator allows 120 seconds per furnace exchange by default. Set `DEEPINFER_DAO_BLOCK_ALLOCATOR_TIMEOUT_MS` to a positive integer to change the deadline.

Dao also manages block references and checks whether a request can acquire both its data blocks and its optional state slot. The native binding keeps the pool storage, mutexes and system clock. Dao converts the clock reading to binary64 milliseconds. Each calling thread reuses a stateless manager session. To override its program, set `DEEPINFER_DAO_BLOCK_MANAGER_DRIVER` to the absolute path of `_block_manager_driver.dao`, alongside `block_manager.dao` and `mtp_varlen.dao`. The manager retries a lost exchange once. `DEEPINFER_DAO_BLOCK_MANAGER_TIMEOUT_MS` sets the deadline for each attempt in positive integer milliseconds (default 120000).

## Prompt log probabilities

`ModelRunner.post_process` calls the existing `update_prompt_logprobs` binding
on the driver during prefill. The [Dao program](../csrc/engine/process_output.dao)
walks rows in order. A missing row (`None`) leaves history untouched. An empty
list participates in accumulation and can return a completed prompt. Only
the last chunk returns a snapshot. The native binding keeps the original
double vectors and sends only flags and indices across the channel.

Set `DEEPINFER_DAO_PROCESS_OUTPUT_DRIVER` to override the program path and
`DEEPINFER_DAO_PROCESS_OUTPUT_TIMEOUT_MS` to change the per-exchange deadline
(default 120000 ms, positive integer). Set both before the first call on a
thread. If a decode row is passed with probabilities, the native check fails
after the update. Earlier writes survive errors. Inspect the request before
retrying to avoid appending a chunk twice.

The [scheduler regression](../scripts/check_scheduler.py) runs the
[prompt checks](../scripts/check_process_output.py) through the native binding
and the original caller method. It compares history, repeated rows, partial
writes, binary64 bit patterns and randomized batches across builds.

## Get the runtime

Daoguan (道观) publishes Xianglu. To reproduce this port’s results, download the archive for your platform from the WangTian (望天) repository using the links below and verify its SHA-256. All three archives contain Xianglu built from DaoCode commit `b076cdb214d3`. This port requires the new predicate results (是/非), mathematical library (九章), and bitwise operators. Keep the bundled tools and seals beside the executable. Results with a different runtime revision require a fresh comparison against the same upstream inputs.

Xianglu’s source is currently maintained privately and is planned for release alongside the main Dao repository. The Xianglu binary distribution terms cover personal study, research and running Dao programs. Commercial use and redistribution require the author's permission. [Xianglu distribution terms on WangTian](https://github.com/rjialondon/WangTian/blob/d32a4dda431b01bc276ca2d2416ef39b2ca838d2/香炉成品/说明.md)

| System | Archive SHA-256 | Download from WangTian |
| --- | --- | --- |
| Linux x86-64 | `cfd95cf026bc7d4017fca3704b80f7d5270b4c87237763427ea1eb5a0d1afdf7` | [香炉-linux-x86_64.tgz](https://raw.githubusercontent.com/rjialondon/WangTian/d32a4dda431b01bc276ca2d2416ef39b2ca838d2/%E9%A6%99%E7%82%89%E6%88%90%E5%93%81/%E9%A6%99%E7%82%89-linux-x86_64.tgz) |
| Linux arm64 | `5343b6c9a3050c6f93040b94f940920636388e1c123e694aa6c4bf1ce84a2ec5` | [香炉-linux-arm64.tgz](https://raw.githubusercontent.com/rjialondon/WangTian/d32a4dda431b01bc276ca2d2416ef39b2ca838d2/%E9%A6%99%E7%82%89%E6%88%90%E5%93%81/%E9%A6%99%E7%82%89-linux-arm64.tgz) |
| macOS arm64 | `0fee888fd91724356ed1abe401119da040dad09a89469069cfacead6f4207d97` | [香炉-macos-arm64.tgz](https://raw.githubusercontent.com/rjialondon/WangTian/d32a4dda431b01bc276ca2d2416ef39b2ca838d2/%E9%A6%99%E7%82%89%E6%88%90%E5%93%81/%E9%A6%99%E7%82%89-macos-arm64.tgz) |

For example, after downloading the Linux x86-64 archive to the current directory, verify it and unpack it as follows. For another platform, substitute the archive name and digest from the table. Keep the extracted directory together. Xianglu locates its signed companion executables under `庖丁刀/` and `画皮/`. Linux requires `libcurl.so.4` and `libedit.so.2`.

```sh
platform=linux-x86_64
sha=cfd95cf026bc7d4017fca3704b80f7d5270b4c87237763427ea1eb5a0d1afdf7
archive="香炉-$platform.tgz"
printf '%s  %s\n' "$sha" "$archive" | shasum -a 256 -c - &&
  mkdir -p "$HOME/.local/share/xianglu" &&
  tar -xzf "$archive" -C "$HOME/.local/share/xianglu" &&
  export DEEPINFER_DAO_FURNACE="$HOME/.local/share/xianglu/香炉-$platform/香炉"
```

## Check the replacement on CPU

From the repository root, run the regression against the delivered tree. The script builds and exercises the native scheduler binding. Its report contains the observed results for comparison with the same inputs on the original code.

```sh
python -I -B DeepInfer/scripts/check_scheduler.py --project DeepInfer --expect dao --expect-sequence dao --expect-mtp dao --expect-allocator dao --expect-manager dao --report /tmp/scheduler-dao.json
```

For a direct comparison, extract the preceding delivery into a temporary directory and run the `upgrade_dao_fixture.py` command from the scheduler workflow on that copy. It adapts the old Dao syntax and verifies every adapted file against the current delivery. Run the same scheduler script against `DeepInfer/` from the preceding delivery at `df057f5` with `--expect dao --expect-sequence dao --expect-mtp dao --expect-allocator dao --expect-manager source`. For the original baseline at `e52cbdd`, use `source` for all five options. Compare the two requests’ draft lengths as sampler and forward timings change, alongside the upstream tests, output tokens and cache state. The `allocator_trajectory` field records both policies’ block IDs, including the retry after a shared block becomes free. The `manager_trajectory` field records both pool counts while a data block and a state slot are shared, the rejected request, its retry and the final counts. The report also records each driver’s actual launches. The CPU tests use controlled timing inputs. Device timings, full model inference and service throughput require the corresponding accelerator environment.

## Run with a model on Linux

Keep `DEEPINFER_DAO_FURNACE` exported. In a supported Linux environment with Python 3.12 and the required accelerator toolchain, enter `DeepInfer/` and use the regular build and inference commands. Choose `ascend` instead of `nvidia` for a CANN build. Set `DEEPINFER_HF_MODEL_DIR` when using a local copy of the model. [Build prerequisites](../README.md#getting-started) · [Offline inference examples](../examples/README.md#offline-inference)

```sh
export DEEPINFER_ACCELERATOR=nvidia
./build.sh
python examples/offline_inference.py
```

## Model metadata and V4 input preparation

The Python module `deepinfer.model_executor.model_metadata_utils` keeps the public
signatures, Python enum mapping and object identities. Its
[Dao program](../deepinfer/model_executor/model_metadata_utils.dao) selects
compression groups, validates configuration, populates the metadata fields and
dispatches the prefill or decode callback. Python retains the live objects,
including the original output buffers. VL prefill updates the result in place.

Set `DEEPINFER_DAO_FURNACE` as above. By default the driver allows 120000 ms per
pipe read or write and retains idle sessions for 1500 ms. Adjust these with
`DEEPINFER_DAO_MODEL_METADATA_TIMEOUT_MS` and `DEEPINFER_DAO_MODEL_METADATA_IDLE_MS`.
Zero idle time releases the sessions after each outer call. Nested calls use
separate sessions. A transport timeout closes the affected sessions and propagates
the error. The deadline does not cover Python callbacks or roll back mutations.

The [metadata checks](../scripts/check_model_metadata.py) compare the module
against the original in both standard and optimized Python. They substitute
observers for device operations. The base and V4 input suites also run the
selected metadata through ModelRunner and the native CPU bindings. The isolated
model and sampling matrices retain their fixed reference inputs and separately
verify the three delivered metadata files.

### Structured output matcher

`deepinfer/structure_output/matcher.dao` manages trigger validation, KMP prefix matching, forced tokens,
EOS accounting, rollback, aborts and future resolution. The original Python API holds tensors, object
references, clocks and futures. xgrammar still compiles grammars and supplies the inner matches and masks.
A worker can reuse its Dao sessions for 1500 ms of inactivity. Set `DEEPINFER_DAO_MATCHER_IDLE_MS=0`
to release them after each outer call. `DEEPINFER_DAO_MATCHER_TIMEOUT_MS` defaults to 120000 ms per
pipe operation. It does not limit Python callbacks or replace the grammar compilation deadline.

Run `python -I -B scripts/check_matcher.py --project . --original /path/to/baseline/DeepInfer --report /tmp/matcher.json`
with the furnace path in `DEEPINFER_DAO_FURNACE`, CPU PyTorch, xgrammar 0.2.9 and transformers 4.50.0.
Repeat with `-O` to check assertion behavior. The test uses a local 96-token vocabulary, the original
builder, and the original C++ row selection function compiled against a small metadata fixture.
It uses ordinary CPU buffers and skips page locking, CUDA events and device-side mask application.

### Asynchronous grammar construction

The same matcher regression now checks seven methods and both nested worker functions from
`deepinfer/structure_output/so_matcher_builder.py`. Its Dao program controls validation, submission,
replay and queue transitions. Python owns the executor, native grammar objects, iterators and callbacks.
The driver calls `pump()` to attach each ready matcher before invoking its callback. An exception in a
callback leaves the old queue in place, including earlier callbacks that have already run. Retrying the
entire queue may repeat their effects.

The CPU fixture executes six original LLMEngine methods with small sequence and scheduler stand-ins.
A two-worker test holds the first compilation until the second result reaches the driver. CPU binding
and NUMA calls are recorded with substitutes. The check does not change the host's affinity.
Builder pipes have their own `DEEPINFER_DAO_SO_BUILDER_TIMEOUT_MS` (120000 per read or write) and
`DEEPINFER_DAO_SO_BUILDER_IDLE_MS` (1500 before release, 0 for immediate release). These limits
do not interrupt a Python callback, native compilation or an executor join.

### Grammar compilation

`deepinfer/structure_output/compiler.dao` selects strict JSON Schema, regular expressions or EBNF.
It controls cache configuration, error categories and cleanup order. Python retains the original
schema, tokenization data, integer byte limits, compiled objects and exception causes. The native
xgrammar library performs compilation and owns the cache. The compiler uses separate Dao sessions.
`DEEPINFER_DAO_COMPILER_TIMEOUT_MS` defaults to 120000 per pipe read or write. It does not interrupt
native compilation. `DEEPINFER_DAO_COMPILER_IDLE_MS` defaults to 1500. Zero closes the sessions
after each outermost call.

The matcher regression also exercises all five compiler methods. It compares cache bytes after
repeated compilation, clearing, rebuilding and closing. For malformed inputs it verifies the full
native cause inside each wrapper before normalizing the leading xgrammar clock across runs.
The builder passes compiled grammars to the matcher for prefix replay and termination checks.

### Structured output masks

`deepinfer/structure_output/mask.dao` controls all six methods of `SoMaskBuffer`. It waits for a pending
reader, clears every row flag including padding, and leaves inactive bits untouched. Decode offsets
include inactive requests. The matcher rolls back accepted draft tokens after the trial. A failed
step aborts only its request. The Python host keeps native metadata, live PyTorch views and CUDA events.
`DEEPINFER_DAO_SO_MASK_TIMEOUT_MS` defaults to 120000 per pipe read or write. This limit does not
interrupt device synchronization or matcher calls. `DEEPINFER_DAO_SO_MASK_IDLE_MS` defaults to 1500.
Zero releases sessions after each outermost call.

The matcher check compares all rows, token traces and error logs with the original in both normal and
optimized Python. It uses the original C++ row selector with CPU tensors. Recording substitutes check
pinned allocation requests and CUDA event order. GPU visibility and kernel execution remain untested.
The target sampling check loads the delivered mask on both Gloo ranks and in the native input matrix.
Separate caller checks for other components keep the baseline mask fixed to isolate their changes.
