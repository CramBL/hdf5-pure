Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not (Get-Command Add-MpPreference -ErrorAction SilentlyContinue)) {
    Write-Output 'Windows Defender cmdlets unavailable; skipping exclusions.'
    exit 0
}

function ConvertTo-NormalizedPath([string]$Path) {
    return $Path.TrimEnd('\', '/')
}

function Get-MissingEntries([string[]]$Desired, $Existing, [switch]$AsPath) {
    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    if ($null -ne $Existing) {
        foreach ($entry in $Existing) {
            $value = [string]$entry
            if ($value) {
                if ($AsPath) {
                    $value = ConvertTo-NormalizedPath $value
                }
                $null = $seen.Add($value)
            }
        }
    }
    return @($Desired | Where-Object {
        $candidate = if ($AsPath) { ConvertTo-NormalizedPath $_ } else { $_ }
        -not $seen.Contains($candidate)
    })
}

$status = $null
try {
    $status = Get-MpComputerStatus -ErrorAction Stop
    Write-Output ($status | Select-Object RealTimeProtectionEnabled, IsTamperProtected | Format-List | Out-String).TrimEnd()
} catch {
    Write-Output "Get-MpComputerStatus failed: $($_.Exception.Message)"
}

$prefs = Get-MpPreference -ErrorAction Stop
Write-Output 'Existing ExclusionPath:'
if ($prefs.ExclusionPath) {
    $prefs.ExclusionPath | ForEach-Object { Write-Output "  $_" }
} else {
    Write-Output '  (none)'
}

# Exclude CI build, cache, and test directories so real-time scanning does not
# slow compilation, archive extraction, or temporary file I/O during tests.
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$rustupHome = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $env:USERPROFILE '.rustup' }

[string[]]$paths = @(@(
    $env:GITHUB_WORKSPACE,
    $env:RUNNER_TEMP,
    $env:RUNNER_TOOL_CACHE,
    $env:TEMP,
    $env:TMP,
    $cargoHome,
    $rustupHome,
    $env:VCPKG_INSTALLATION_ROOT
) | Where-Object { $_ } | ForEach-Object { ConvertTo-NormalizedPath $_ } | Select-Object -Unique)

[string[]]$missingPaths = @(Get-MissingEntries -Desired $paths -Existing $prefs.ExclusionPath -AsPath)
if ($missingPaths.Count -gt 0) {
    Add-MpPreference -ExclusionPath $missingPaths
    Write-Output "Added ExclusionPath entries: $($missingPaths -join ', ')"
} else {
    Write-Output 'All ExclusionPath entries already set; skipping.'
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

[string[]]$missingProcesses = @(Get-MissingEntries -Desired $processes -Existing $prefs.ExclusionProcess)
if ($missingProcesses.Count -gt 0) {
    Add-MpPreference -ExclusionProcess $missingProcesses
    Write-Output "Added ExclusionProcess entries: $($missingProcesses -join ', ')"
} else {
    Write-Output 'All ExclusionProcess entries already set; skipping.'
}

foreach ($name in @(
    'DisableRealtimeMonitoring',
    'DisableArchiveScanning',
    'DisableBehaviorMonitoring',
    'DisableIOAVProtection',
    'DisableScriptScanning'
)) {
    $current = $prefs.$name
    if ($current -eq $true) {
        Write-Output "Skipping $name (already True)"
        continue
    }
    if ($name -eq 'DisableRealtimeMonitoring' -and $null -ne $status -and -not $status.RealTimeProtectionEnabled) {
        Write-Output "Skipping $name (RealTimeProtectionEnabled already False)"
        continue
    }
    try {
        $arg = @{ $name = $true }
        Set-MpPreference @arg -ErrorAction Stop
        Write-Output "Set $name = True (was $current)"
    } catch {
        Write-Output "Skipping $name`: $($_.Exception.Message)"
    }
}
