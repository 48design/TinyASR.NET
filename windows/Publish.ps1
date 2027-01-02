# Creates a self-contained win-x64 build. Rust is only needed when rebuilding the reference.
param(
    [string] $ReferenceBinary,
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '../artifacts')
)

$ErrorActionPreference = 'Stop'
$output = [IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory))
if (!$ReferenceBinary) {
    $referenceDir = Join-Path $output.FullName 'reference'
    & (Join-Path $PSScriptRoot 'BuildReference.ps1') -OutputDirectory $referenceDir
    $ReferenceBinary = Join-Path $referenceDir 'tinyasr-reference.exe'
}
$reference = (Resolve-Path -LiteralPath $ReferenceBinary).Path
$work = Join-Path $output.FullName ('win-x64-' + [Guid]::NewGuid().ToString('N'))
$zip = Join-Path $output.FullName 'TinyASR-Benchmark-win-x64.zip'
try {
    $project = Join-Path $PSScriptRoot 'TinyASR.Benchmark.csproj'
    & dotnet publish $project -c Release -r win-x64 --self-contained true -o $work -m:1 --disable-build-servers -p:UseSharedCompilation=false -p:PublishSingleFile=true -p:DebugSymbols=false -p:DebugType=None "-p:RustBinary=$reference"
    if ($LASTEXITCODE -ne 0) { throw 'Windows publish failed.' }

    foreach ($relative in @('reference/tinyasr-reference.exe', 'TinyASR.Benchmark.exe', 'README.md',
        'Benchmark-AB.cmd', 'Benchmark-Profile.cmd', 'Benchmark-Packed.cmd',
        'licenses/dotnet-LICENSE.txt', 'licenses/dotnet-THIRD-PARTY-NOTICES.txt',
        'licenses/ILGPU-LICENSE.txt', 'licenses/Concentus.txt', 'licenses/Snappier.txt', 'licenses/LICENSE', 'licenses/NOTICE.md')) {
        if (!(Test-Path -LiteralPath (Join-Path $work $relative) -PathType Leaf)) { throw "Missing $relative" }
    }
    if ((Get-FileHash -LiteralPath $reference).Hash -ne (Get-FileHash -LiteralPath (Join-Path $work 'reference/tinyasr-reference.exe')).Hash) {
        throw 'Rust binary changed during publish.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $pending = $work + '.zip'
    [IO.Compression.ZipFile]::CreateFromDirectory($work, $pending, [IO.Compression.CompressionLevel]::Optimal, $false)
    Move-Item -LiteralPath $pending -Destination $zip -Force
    Get-FileHash -LiteralPath $zip -Algorithm SHA256
}
finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
}
