# Build-time only. End users run the packaged benchmark without Git or Rust.
param(
    [string] $OutputDirectory = (Join-Path $PSScriptRoot '../artifacts/reference'),
    [ValidateSet('x86_64-pc-windows-msvc', 'x86_64-pc-windows-gnu')]
    [string] $Target = 'x86_64-pc-windows-msvc'
)

$ErrorActionPreference = 'Stop'
$revision = 'caecfc07cc1ebc5cc13337642ae7641c56455a6d'
$repository = 'https://github.com/dkaraush/tinyasr.git'
$work = Join-Path ([IO.Path]::GetTempPath()) ('tinyasr-reference-' + [Guid]::NewGuid().ToString('N'))
$source = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../bench/live.rs')).Path

function Invoke-ReferenceBuildTool([string] $Program) {
    & $Program @args
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE." }
}

$null = New-Item -ItemType Directory -Path $work
try {
    # Pull just the source and build metadata. Upstream also stores over a GB of models.
    Invoke-ReferenceBuildTool git -C $work init --quiet
    Invoke-ReferenceBuildTool git -C $work remote add origin $repository
    Invoke-ReferenceBuildTool git -C $work config remote.origin.promisor true
    Invoke-ReferenceBuildTool git -C $work config remote.origin.partialclonefilter blob:none
    Invoke-ReferenceBuildTool git -C $work sparse-checkout set --no-cone '/src/' '/Cargo.toml' '/LICENSE'
    Invoke-ReferenceBuildTool git -C $work fetch --no-tags --depth=1 --filter=blob:none origin $revision
    Invoke-ReferenceBuildTool git -C $work -c core.autocrlf=false checkout --detach --quiet FETCH_HEAD
    if ((Invoke-ReferenceBuildTool git -C $work rev-parse HEAD) -ne $revision) {
        throw 'Unexpected upstream commit.'
    }

    # Use a response file so Windows PowerShell also passes the feature quotes intact.
    $features = Join-Path $work 'features.rsp'
    [IO.File]::WriteAllLines($features, @('--cfg', 'feature="std"', '--cfg', 'feature="default"'), [Text.Encoding]::ASCII)
    $library = Join-Path $work 'libtinyasr.rlib'
    $binary = Join-Path $work 'tinyasr-reference.exe'
    $flags = @()
    if ($Target -eq 'x86_64-pc-windows-gnu') { $flags = @('-C', 'link-arg=-Wl,--no-insert-timestamp') }
    Copy-Item -LiteralPath $source -Destination (Join-Path $work 'live.rs')
    Push-Location -LiteralPath $work
    try {
        Invoke-ReferenceBuildTool rustc --edition 2024 -O -C panic=abort -C codegen-units=1 --crate-name tinyasr --crate-type rlib --target $Target "@$features" src/lib.rs -o $library
        Invoke-ReferenceBuildTool rustc --edition 2024 -O -C panic=abort -C strip=symbols --target $Target @flags live.rs --extern "tinyasr=$library" -o $binary
    }
    finally { Pop-Location }

    $output = [IO.Directory]::CreateDirectory($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputDirectory))
    $destination = Join-Path $output.FullName 'tinyasr-reference.exe'
    Copy-Item -LiteralPath $binary -Destination $destination -Force
    Get-FileHash -LiteralPath $destination -Algorithm SHA256
}
finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
