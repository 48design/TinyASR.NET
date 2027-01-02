using TinyAsr.Gpu;

static void Test(IlgpuAccelerator device)
{
    Console.WriteLine($"{device.Name} passed {DeviceChecks.Verify(device)} projection values.");
    int blocks = DeviceChecks.VerifyBlocks(device);
    Console.WriteLine($"{device.Name} passed {blocks} block values, accounting and disposal (packed={device.GetProfile().Packed}).");
}

foreach (bool packed in new[] { false, true })
{
    foreach (bool profile in new[] { false, true })
    {
        using var simulator = IlgpuAccelerator.Simulate(profile, packed);
        Test(simulator);
    }
    using var cuda = IlgpuAccelerator.TryCreateCuda(out var error, 0, profile: true, packed);
    if (cuda != null) Test(cuda);
    else if (args.Contains("--require-cuda")) throw new Exception(error);
    else Console.WriteLine($"CUDA unavailable, CPU fallback selected. {error}");
}
