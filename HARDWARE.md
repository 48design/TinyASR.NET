# CPU calibration and optional CUDA acceleration

The ordinary recognizer runs on one CPU thread by default. It requires no GPU runtime or external packages. The hardware options overload enables local thread calibration.

## CPU calibration

```csharp
using TinyAsr;

using var recognizer = new Recognizer("fr-de.tzf.gz", "de",
    new HardwareOptions { MaxThreads = 4 });
foreach (var choice in recognizer.ThreadSelections)
    Console.WriteLine($"{choice.Rows} rows, {choice.Threads} threads, {choice.SelectedMicroseconds:F1} µs");
```

With `AutoTune = true` (the default for this overload), construction benchmarks one packed INT4 layer from the loaded model using deterministic synthetic activations at 32, 128 and 512 rows. The candidates are one thread, powers of two up to the configured cap and the cap itself, with at least eight rows per worker. The default cap is the smaller of eight and the available logical processor count. The accepted range is 1–64.

Each candidate must reproduce the single-thread output exactly in a warm-up. Five timed rounds rotate the execution order. A candidate replaces the current selection only when its median elapsed time improves by more than 10%. The three selections cover fewer than 64 rows, 64–255 rows and 256 or more rows. Work below 16 rows or 1,048,576 multiply-accumulates stays serial. This estimates scheduling costs for INT4 and unpacked floating-point projections. Other kernels retain their own execution paths. A tuning result measures one projection, not full utterance latency.

Selections stay with the recognizer. Construct the recognizer before starting capture, with the CPU affinity and load expected during use. Calibration adds startup work. Use `AutoTune = false` for the fixed threshold policy or `MaxThreads = 1` for serial CPU execution. A custom `Scheduler` must observe the same synchronous contract as `ParallelFor` and also participates in calibration. The prepacked CPU cache supports the hardware options overload of `Recognizer.OpenCached`.

## Experimental CUDA backend

Reference [gpu/TinyAsr.Gpu.csproj](gpu/TinyAsr.Gpu.csproj) or build the [two local preview packages](PACKAGING.md#local-cuda-preview). This optional project uses ILGPU 1.5.3 with dynamic kernel compilation and requires a compatible NVIDIA driver to execute on CUDA. It is separate from the core build and package. Use the regular managed runtime for this backend.

```csharp
using TinyAsr;
using TinyAsr.Gpu;

using var cuda = IlgpuAccelerator.TryCreateCuda(out string? error);
if (error != null) Console.Error.WriteLine(error);
using var model = new Recognizer("fr-de.tzf.gz", "de",
    new HardwareOptions { Accelerator = cuda, MaxThreads = 4 });
Console.WriteLine(model.Transcribe(samples));
Console.WriteLine($"Accelerated projections: {model.AcceleratedProjections}");
if (model.AcceleratorError != null) Console.Error.WriteLine(model.AcceleratorError);
```

A missing driver or device returns a null accelerator. The caller owns the accelerator and must dispose it after the recognizer. Keep the recognizer on a single calling thread at a time. A shared accelerator serializes device calls and reuses device buffers.

The accelerator uploads packed four-bit weights and scales at load time. It needs the original signed codes, so enabling it bypasses the prepacked CPU cache. CPU weights stay available for recovery. The device caches biases and retains buffers at their high-water marks. Model loading, memory use and calibration can outweigh any GPU savings. Leave the accelerator unset for CPU-only workloads, especially when an LLM needs the available VRAM.

### What runs on the device

The optional `IFeedForwardAccelerator` extends `IInt4Accelerator`. Existing implementations of `IInt4Accelerator` and `IDeviceMatrix` continue to work. A block takes an immutable host input and a separate output. The backend determines the lifetime of intermediates and must complete the readback before returning.

For an eligible Zipformer feed-forward pair the ILGPU implementation uploads the residual input once. It quantizes groups of 64, projects with bias and SwooshL, quantizes the hidden tensor and projects with bias plus the residual. These four kernels use one stream and share quantization buffers. Only the result returns to the host. A failed operation leaves the original residual available for a CPU recomputation. Set `UseFeedForwardBlocks = false` for the per-projection path, which also adds bias on the device. Other encoder operations such as normalization, attention mixing and convolutions continue to use the CPU. Their eligible INT4 projections can still run individually on CUDA.

The default kernels use packed weights and explicit rounding. To try warp-level quantization and signed DP4A, call `IlgpuAccelerator.TryCreateCuda(out var error, 0, profile: false, packed: true)`. Packed mode requires 32-lane warps and NVIDIA compute capability 6.1 or later. Driver and ILGPU support are also necessary. Keep it opt-in until it passes the [physical comparison](GPU_PERFORMANCE.md) on the intended machine. A CUDA installation alone does not establish a speed advantage.

### Selection and recovery

- The default threshold is 67,108,864 multiply-accumulates per projection. Both projections in a compatible pair have the same count. Use `MinimumDeviceOperations` to change it. `AutoTune` controls CPU tuning separately.
- For each eligible matrix or block used on the device, the initial call compares against its own CPU result. The host value is returned. Both outputs must be finite and every element must agree within `1e-5 × (1 + abs(cpu))`. The timing cache never transfers numerical trust to another matrix. Later calls rely on the verified implementation.
- With `RequireDeviceSpeedup = true`, the first use of a new shape warms both paths before timing. Three paired trials alternate execution order. The median synchronized device time, including transfers, must be below 95% of the CPU median. Blocks are timed end to end. `Recognizer.DeviceSelections` exposes the measured medians and choices.
- The recognizer caches decisions per input and output dimension, power-of-two row range, block or single projection, and streaming or full-context encoder pass. Live corrections use the full-context encoder. Calibration stops admitting new shapes after 24 decisions or 500 ms of completed timed batches. An in-progress batch may exceed that time. Unseen shapes then stay on the CPU. The limit excludes uploads and first-use verification.
- Set `RequireDeviceSpeedup = false` to force eligible verified work, including on slow hardware. A mismatch or a reported device failure disables device execution for that recognizer, frees its matrices and preserves the CPU path. Check `AcceleratorError`. Cancellation propagates to the caller.
- `AcceleratedProjections` counts results used by the recognizer. An accepted block adds two projections and one to `AcceleratedFeedForwardBlocks`. `GetProfile()` also counts device trials. `ResetProfile()` clears interval measurements while retaining initialization time and current device memory. Enable `profile: true` only for diagnostics. Stream markers and explicit waits affect timing.

### Validation

```powershell
dotnet run -c Release --project gpu/tests/GpuTests.csproj
dotnet run -c Release --project gpu/tests/GpuTests.csproj -- --require-cuda
```

The first command exercises scalar and warp paths on the ILGPU CPU simulator with profiling on and off, then uses CUDA when available. The second fails if either CUDA variant is unavailable. Each pass checks 3,621 projection values and 5,760 block values against CPU references, including zero groups, signed ties, non-square shapes, variable batches, bias changes, buffer reuse, alias rejection and disposal. The simulator emulates the packed integer products. Native DP4A still requires hardware validation. Model tests also inject corruption, cancellation and a failure after writing part of a result.
