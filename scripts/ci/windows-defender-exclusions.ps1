Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) {
    Write-Output 'Windows Defender cmdlets unavailable; skipping exclusions.'
    exit 0
}

# Exclude CI build, cache, and test directories so real-time scanning does not
# slow compilation, archive extraction, or temporary file I/O during tests.
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE '.rustup' }

[string[]]$paths = @(
    $env:GITHUB_WORKSPACE,
    $env:RUNNER_TEMP,
    $env:RUNNER_TOOL_CACHE,
    $env:TEMP,
    $env:TMP,
    $cargoHome,
    $rustupHome,
    $env:VCPKG_INSTALLATION_ROOT
) | Where-Object { $_ } | Select-Object -Unique

if ($paths.Count -gt 0) {
    Add-MpPreference -ExclusionPath $paths
}

[string[]]$processes = @(
    'cargo.exe',
    'rustc.exe',
    'rustdoc.exe',
    'cargo-nextest.exe',
    'link.exe',
    'lld-link.exe',
    'cmake.exe',
    'cl.exe',
    'vcpkg.exe'
)
Add-MpPreference -ExclusionProcess $processes

foreach ($preference in @(
    @{ DisableRealtimeMonitoring = $true },
    @{ DisableArchiveScanning = $true },
    @{ DisableBehaviorMonitoring = $true },
    @{ DisableIOAVProtection = $true },
    @{ DisableScriptScanning = $true }
)) {
    try {
        Set-MpPreference @preference -ErrorAction Stop
    } catch {
        $name = $preference.Keys | Select-Object -First 1
        Write-Output "Skipping $name`: $($_.Exception.Message)"
    }
}
