# CPU calibration and optional CUDA projections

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

Reference [gpu/TinyAsr.Gpu.csproj](gpu/TinyAsr.Gpu.csproj) explicitly. This optional project uses ILGPU 1.5.3 with dynamic kernel compilation and requires a compatible NVIDIA driver to execute on CUDA. It is separate from the core build and package. Use the regular managed runtime for this backend.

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

When enabled, the model uploads packed four-bit weights and scales at load time. The accelerator needs the original signed codes, so enabling it bypasses the prepacked CPU cache. The CPU weights remain available for recovery. Eligible projections use a GPU kernel to quantize input groups of 64 values, then a second kernel computes their grouped products. The host applies any bias after readback. The remaining speech pipeline runs on the CPU.

By default, only INT4 layers with at least 67,108,864 multiply-accumulates per invocation are candidates. Set `MinimumDeviceOperations` to change this threshold. For the first eligible call of each layer, the CPU provides the returned value. The device result must agree within `1e-5 × (1 + abs(cpu))` per element. A numerical mismatch or a device exception disables the backend for that recognizer, frees uploaded matrices and returns to CPU inference.

The first trial includes device transfers and is a single timing sample. Slower layers remain on the CPU. Set `RequireDeviceSpeedup = false` to exercise verified layers regardless of measured time. The timing gate and numerical check run once per layer. Different batch lengths and floating-point rounding can change subsequent performance and recognition output. Check latency, word errors and `AcceleratedProjections` with representative recordings before enabling this in production.

## Verification

```text
dotnet run -c Release --project gpu/tests/GpuTests.csproj
```

The test compares 3,621 output values with a scalar INT4 reference using ILGPU's CPU accelerator. It repeats the checks on CUDA when a device is available. The CPU simulator passed on the development host, which had no CUDA device. Physical GPU performance and correctness remain unverified. The main integration tests also inject an invalid accelerator, verify numerical rejection and compare the recovered transcript with serial recognition.

### CPU diagnostic

A Release run on the shared virtual AMD EPYC 9V74 used .NET 11.0.1, Linux affinity 5–8 and `DOTNET_PROCESSOR_COUNT=4`. Each cap used a fresh recognizer in a new process. The table shows the selected worker count and the median for the selected projection in microseconds.

| Worker cap | 32 rows | 128 rows | 512 rows |
|---|---:|---:|---:|
| 2 | 1 / 26.0 µs | 1 / 101.3 µs | 1 / 445.2 µs |
| 4 | 1 / 39.4 µs | 1 / 119.4 µs | 1 / 2,223.9 µs |

No parallel candidate cleared the 10% margin at either cap in this run. The serial baseline itself varied substantially under contention. Recalibrate on the target machine. Both tuned recognizers reproduced the fixed single-thread offline and streaming transcripts and all 22 streaming word records, including timestamps, on German MLS clip 4705_13109_000003 with 1,600-sample packets. See [the input preparation steps](SPEECH.md).
