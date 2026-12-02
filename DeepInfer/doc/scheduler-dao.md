# Running the Dao scheduler

The native `Scheduler` binding runs its scheduling decisions through Xianglu (香炉). Existing Python callers continue to use `Scheduler.schedule()` and `process_outputs()`. The Python package supplies the Dao driver and modules. Set `DEEPINFER_DAO_FURNACE` to the absolute path of the Xianglu executable before starting Python or worker processes.

## Get the runtime

Get the archive for your machine from the pinned WangTian release. All three builds use DaoCode commit `dddface150ad`. WangTian supplies Xianglu under separate terms for personal study, research and running Dao programs. Commercial use and redistribution require the author's permission. [Publisher's terms](https://github.com/rjialondon/WangTian/blob/f83f37a162dd66be2204bdda3dcd28adb36ec177/香炉成品/说明.md)

| System | Archive SHA-256 | Publisher download |
| --- | --- | --- |
| Linux x86-64 | `295334e6da701fd2cc2b3e4a2ec5a790b15869c7055b627b1cd042927c089a1d` | [香炉-linux-x86_64.tgz](https://raw.githubusercontent.com/rjialondon/WangTian/f83f37a162dd66be2204bdda3dcd28adb36ec177/%E9%A6%99%E7%82%89%E6%88%90%E5%93%81/%E9%A6%99%E7%82%89-linux-x86_64.tgz) |
| Linux arm64 | `dd184a73a7bc22b731e488b6a715c458471df194fb2d5c74282d6beddc6c82e8` | [香炉-linux-arm64.tgz](https://raw.githubusercontent.com/rjialondon/WangTian/f83f37a162dd66be2204bdda3dcd28adb36ec177/%E9%A6%99%E7%82%89%E6%88%90%E5%93%81/%E9%A6%99%E7%82%89-linux-arm64.tgz) |
| macOS arm64 | `aff7ea07dd6292bf072fa1605c00b542de95735ec1f6fe8a349591e40fd938d2` | [香炉-macos-arm64.tgz](https://raw.githubusercontent.com/rjialondon/WangTian/f83f37a162dd66be2204bdda3dcd28adb36ec177/%E9%A6%99%E7%82%89%E6%88%90%E5%93%81/%E9%A6%99%E7%82%89-macos-arm64.tgz) |

For example, after downloading the Linux x86-64 archive to the current directory, verify it and unpack it as follows. For another platform, substitute the archive name and digest from the table. Keep the extracted directory together. Xianglu locates its signed companion executables under `庖丁刀/` and `画皮/`. Linux requires `libcurl.so.4` and `libedit.so.2`.

```sh
platform=linux-x86_64
sha=295334e6da701fd2cc2b3e4a2ec5a790b15869c7055b627b1cd042927c089a1d
archive="香炉-$platform.tgz"
printf '%s  %s\n' "$sha" "$archive" | shasum -a 256 -c - &&
  mkdir -p "$HOME/.local/share/xianglu" &&
  tar -xzf "$archive" -C "$HOME/.local/share/xianglu" &&
  export DEEPINFER_DAO_FURNACE="$HOME/.local/share/xianglu/香炉-$platform/香炉"
```

## Check the replacement on CPU

From the repository root, run the regression against the delivered tree. The script builds and exercises the native scheduler binding. Its report contains the observed results for comparison with the same inputs on the original code.

```sh
python -I -B DeepInfer/scripts/check_scheduler.py --project DeepInfer --expect dao --report /tmp/scheduler-dao.json
```

To reproduce the reference, run the same script with `--project` pointing at the `DeepInfer/` tree from public baseline `e52cbdd` and use `--expect source --report /tmp/scheduler-source.json`. Compare the `cases` and `trajectory` fields of the two reports. The latter records the next token, cache and resource state for two requests on the same scheduler. The CPU checks exercise request scheduling and output processing. Target-device streams, memory copies, full checkpoint inference and service throughput require the corresponding accelerator environment.

## Run with a model on Linux

Keep `DEEPINFER_DAO_FURNACE` exported. In a supported Linux environment with Python 3.12 and the required accelerator toolchain, enter `DeepInfer/` and use the regular build and inference commands. Choose `ascend` instead of `nvidia` for a CANN build. Set `DEEPINFER_HF_MODEL_DIR` when using a local copy of the model. [Build prerequisites](../README.md#getting-started) · [Offline inference examples](../examples/README.md#offline-inference)

```sh
export DEEPINFER_ACCELERATOR=nvidia
./build.sh
python examples/offline_inference.py
```
