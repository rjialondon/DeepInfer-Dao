# Worker step execution on Xianglu

The engine calls the existing Python `Worker` interface. Dao controls when the Worker runs the model, corrects sequence lengths, samples, delivers the previous step and flushes pending work. The Python host retains tensors, events, callbacks and the objects returned by context managers. It starts the Worker driver through the shared DFlash and V4 transport. The model runner, scheduler and device backends continue to provide their respective operations. Set `DEEPINFER_DAO_FURNACE` to the published Xianglu executable for your platform. [Runtime setup](scheduler-dao.md#get-the-runtime)

## Reproduce the CPU comparison

Use Bash from the repository root with Gloo-enabled CPU PyTorch, NumPy, setuptools, wheel, Python development headers, and a C++20 compiler compatible with your PyTorch build. The process tests need loopback communication and POSIX shared memory. The first command below lists the reference files required from the original revision. The last two commands exercise the checkout and a relocated wheel built from its source distribution.

```bash
work=$(mktemp -d)
python -I -B DeepInfer/scripts/check_worker.py --list-sources > "$work/references"
refs=()
while IFS= read -r path; do refs+=("DeepInfer/$path"); done < "$work/references"
git archive e52cbddcc2450e04804bb551eaa28ef675ab6871 "${refs[@]}" | tar -x -C "$work"
python -I -B DeepInfer/scripts/check_worker.py --project DeepInfer \
    --original "$work/DeepInfer" --report "$work/worker.json"
python -I -B DeepInfer/scripts/check_scheduler_package.py --root DeepInfer \
    --worker-original "$work/DeepInfer" --report "$work/packaging.json"
```

Two requests share a batch for one prefill and three decode steps. They exchange rows during decoding. The tests track the tokens and drafts of each request through the physical cache slots and check when each reaches the engine in immediate and deferred mode. The same inputs go through the original and Dao versions of the Worker and sampling components in all four pairings. Changing the last prompt token of request 1 from 2 to 3 moves its final token from 8 to 9. Request 2 still finishes at 14, with the same draft history and cache. The reference Worker also provides expected behavior when a new sample fails with a previous result still pending.

Separate tests run native sequence-length correction, two Gloo processes, and a native POSIX shared-memory command ring. The CPU workload uses controlled weights, tensor operations and device-event stand-ins. Production GPU events, graph capture, numerical accuracy with full model weights and multi-device throughput require target hardware. [Worker regression workflow](../../.github/workflows/worker-dao.yml)
