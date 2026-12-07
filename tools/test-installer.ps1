<#
.SYNOPSIS
  Silent install / uninstall test for the Lip Recorder NSIS installer.

.DESCRIPTION
  Run it against a TEST build made with the test overrides (test app ID, sandbox folder names
  from build/installer-test.nsh). That keeps the test away from the real installed copy, the
  real shortcuts and the user's data. Steps:
    1. Snapshot the real install, data folders, shortcuts and uninstall entries.
    2. Silent per-user install into a scratch folder. Check files, shortcuts, uninstall entry,
       version info, and that nothing auto-launched.
    3. Plant sentinel data, an engine folder and running processes. Silent uninstall. Check that
       the install folder, uninstall entry, shortcuts, engine folder and processes are gone and
       the data sentinel survived.
    4. Install again, then uninstall with --updated. The engine and data sentinels must survive.
    5. Snapshot again and diff against step 1. Any difference fails the test.

.PARAMETER Installer
  Path to the test installer exe.

.PARAMETER InstallDir
  Scratch install folder. Must not exist and must not contain spaces.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\test-installer.ps1 -Installer <path>
#>
param(
  [Parameter(Mandatory = $true)][string]$Installer,
  [string]$InstallDir = (Join-Path $env:TEMP 'lip-recorder-install-test')
)

$ErrorActionPreference = 'Stop'
$script:failures = 0
$script:checks = 0

function Check([bool]$ok, [string]$what) {
  $script:checks++
  if ($ok) { Write-Output "PASS  $what" } else { $script:failures++; Write-Output "FAIL  $what" }
}

function Wait-Until([scriptblock]$cond, [int]$seconds = 180) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.Elapsed.TotalSeconds -lt $seconds) {
    if (& $cond) { return $true }
    Start-Sleep -Milliseconds 500
  }
  return $false
}

# Sandbox names used by the test build. Refuse to run if they look like the real ones.
$DataDir    = Join-Path $env:APPDATA 'lip-recorder-installtest'
$EngineDir  = Join-Path $env:LOCALAPPDATA 'lip-recorder-installtest-engine'
$RealData   = Join-Path $env:APPDATA 'lip-recorder'
$RealEngine = Join-Path $env:LOCALAPPDATA 'lip-recorder-engine'
if ($DataDir -eq $RealData -or $EngineDir -eq $RealEngine) { throw 'Sandbox folder names collide with the real ones. Aborting.' }
if ($InstallDir -match '\s') { throw 'InstallDir must not contain spaces (the /D= argument is unquoted).' }
if (Test-Path -LiteralPath $InstallDir) { throw "InstallDir already exists: $InstallDir" }
if (-not (Test-Path -LiteralPath $Installer)) { throw "Installer not found: $Installer" }

$AppExe   = 'Lip Recorder.exe'
$UninstEx = 'Uninstall Lip Recorder.exe'
$Expected = @(
  $AppExe, $UninstEx,
  'resources\app\package.json', 'resources\app\electron\main.js', 'resources\app\server.mjs',
  'resources\app\public\index.html', 'resources\bin\ffmpeg.exe'
)
$ShortcutNames = @('Lip Recorder Test.lnk')

function Get-State {
  $lines = @()
  foreach ($d in @($RealData, (Join-Path $env:APPDATA 'Lip Recorder'), $RealEngine,
                   'C:\Program Files\Lip Recorder', (Join-Path $env:LOCALAPPDATA 'Programs\Lip Recorder'))) {
    if (Test-Path -LiteralPath $d) {
      $f = @(Get-ChildItem -LiteralPath $d -Recurse -File -Force -ErrorAction SilentlyContinue)
      $bytes = ($f | Measure-Object -Property Length -Sum).Sum
      $lines += "DIR  $d files=$($f.Count) bytes=$bytes"
    } else { $lines += "DIR  $d absent" }
  }
  # Desktop: top level only (the project folder may sit on the Desktop). Start menu: recursive.
  Get-ChildItem -LiteralPath "$env:USERPROFILE\Desktop" -Filter 'Lip*' -Force -ErrorAction SilentlyContinue |
    ForEach-Object { $lines += "LNK  $($_.FullName)" }
  foreach ($d in @("$env:APPDATA\Microsoft\Windows\Start Menu\Programs", "$env:ProgramData\Microsoft\Windows\Start Menu\Programs")) {
    Get-ChildItem -LiteralPath $d -Recurse -Filter 'Lip*' -Force -ErrorAction SilentlyContinue |
      ForEach-Object { $lines += "LNK  $($_.FullName)" }
  }
  foreach ($hive in 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall',
                    'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall',
                    'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall') {
    Get-ChildItem -LiteralPath $hive -ErrorAction SilentlyContinue | ForEach-Object {
      $lines += "REG  $($_.Name) name=$((Get-ItemProperty -LiteralPath $_.PSPath).DisplayName)"
    }
  }
  $lines | Sort-Object
}

function Get-TestUninstallKey {
  $want = $InstallDir.TrimEnd('\')
  Get-ChildItem -LiteralPath 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall' -ErrorAction SilentlyContinue |
    Where-Object {
      $p = Get-ItemProperty -LiteralPath $_.PSPath
      ($p.InstallLocation -and $p.InstallLocation.TrimEnd('\') -ieq $want) -or
      ($p.UninstallString -and $p.UninstallString -like "*$want*")
    }
}

function Get-ShortcutTarget([string]$lnk) {
  $sh = New-Object -ComObject WScript.Shell
  try { return $sh.CreateShortcut($lnk).TargetPath } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($sh) }
}

function Get-TestShortcuts {
  $found = @()
  foreach ($n in $ShortcutNames) {
    foreach ($p in @((Join-Path ([Environment]::GetFolderPath('Desktop')) $n),
                     (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\$n"))) {
      if (Test-Path -LiteralPath $p) { $found += $p }
    }
  }
  return @($found)
}

function Install-Test {
  $p = Start-Process -FilePath $Installer -ArgumentList @('/S', '/currentuser', "/D=$InstallDir") -PassThru -Wait
  return $p.ExitCode
}

function Uninstall-Test([string[]]$extraArgs = @()) {
  $args = @('/S') + $extraArgs
  Start-Process -FilePath (Join-Path $InstallDir $UninstEx) -ArgumentList $args | Out-Null
  # The uninstaller copies itself out of the install folder and returns at once, so poll.
  [void](Wait-Until { -not (Test-Path -LiteralPath $InstallDir) } 180)
}

function Start-Sentinel([string]$dir, [string]$name = 'lr-test-sentinel.exe') {
  $exe = Join-Path $dir $name
  Copy-Item -LiteralPath (Join-Path $env:SystemRoot 'System32\PING.EXE') -Destination $exe -Force
  return (Start-Process -FilePath $exe -ArgumentList @('-n', '900', '127.0.0.1') -WindowStyle Hidden -PassThru).Id
}

$script:sentinelPids = @()
$before = $null
try {
  $hash = (Get-FileHash -LiteralPath $Installer -Algorithm SHA256).Hash
  $size = (Get-Item -LiteralPath $Installer).Length
  Write-Output "Installer: $Installer"
  Write-Output "Size: $size bytes   SHA256: $hash"
  Write-Output "Scratch install: $InstallDir"
  Write-Output ''

  Write-Output '== 1. Snapshot real state (before)'
  $before = Get-State
  $before | ForEach-Object { Write-Output "   $_" }
  Write-Output ''

  Write-Output '== 2. Silent per-user install'
  $code = Install-Test
  Check ($code -eq 0) "silent install exit code is 0 (got $code)"
  foreach ($f in $Expected) { Check (Test-Path -LiteralPath (Join-Path $InstallDir $f)) "installed file present: $f" }

  $key = @(Get-TestUninstallKey)
  Check ($key.Count -eq 1) 'uninstall entry found under HKCU for the scratch folder'
  if ($key.Count -ge 1) {
    $p = Get-ItemProperty -LiteralPath $key[0].PSPath
    Check ($p.DisplayName -eq 'Lip Recorder') "DisplayName = Lip Recorder (got '$($p.DisplayName)')"
    Check ($p.DisplayVersion -eq '0.2.0') "DisplayVersion = 0.2.0 (got '$($p.DisplayVersion)')"
    Check ($p.Publisher -eq 'AbhayShah06') "Publisher = AbhayShah06 (got '$($p.Publisher)')"
    $iconOk = ($p.DisplayIcon -like "*$AppExe*") -or ($p.DisplayIcon -like '*uninstallerIcon.ico')
    Check $iconOk "DisplayIcon is the app exe or the uninstaller icon (got '$($p.DisplayIcon)')"
    if ($p.DisplayIcon -like '*uninstallerIcon.ico') { Check (Test-Path -LiteralPath $p.DisplayIcon) 'uninstaller icon file exists in the install folder' }
    Check ($p.UninstallString -like "*$UninstEx*") 'UninstallString points at the uninstaller'
    Check ($p.NoModify -eq 1 -or $p.NoModify -eq $null) 'no Modify/Repair buttons (NoModify)'
  }

  $appPath = Join-Path $InstallDir $AppExe
  if (Test-Path -LiteralPath $appPath) {
    $v = (Get-Item -LiteralPath $appPath).VersionInfo
    Check ($v.CompanyName -eq 'AbhayShah06') "exe CompanyName = AbhayShah06 (got '$($v.CompanyName)')"
    Check ($v.FileVersion -like '0.2.0*') "exe FileVersion starts 0.2.0 (got '$($v.FileVersion)')"
  }

  $desk = Join-Path ([Environment]::GetFolderPath('Desktop')) $ShortcutNames[0]
  $startMenu = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\$($ShortcutNames[0])"
  Check (Test-Path -LiteralPath $desk) 'desktop shortcut created'
  Check (Test-Path -LiteralPath $startMenu) 'start menu shortcut created'
  foreach ($lnk in @($desk, $startMenu)) {
    if (Test-Path -LiteralPath $lnk) {
      Check ((Get-ShortcutTarget $lnk) -ieq $appPath) "shortcut target is the scratch app: $(Split-Path $lnk -Leaf)"
    }
  }

  $running = @(Get-CimInstance Win32_Process | Where-Object { $_.Path -and $_.Path.StartsWith($InstallDir, 'CurrentCultureIgnoreCase') })
  Check ($running.Count -eq 0) 'silent install did not auto-launch the app'
  Write-Output ''

  Write-Output '== 3. Silent uninstall with sentinels planted'
  New-Item -ItemType Directory -Force -Path (Join-Path $DataDir 'logs') | Out-Null
  New-Item -ItemType Directory -Force -Path $EngineDir | Out-Null
  Set-Content -LiteralPath (Join-Path $DataDir 'recordings-sentinel.txt') -Value 'keep me' -Encoding ascii
  Set-Content -LiteralPath (Join-Path $EngineDir 'engine-sentinel.bin') -Value 'remove me' -Encoding ascii
  # Stand-in for a running instance: a harmless process named like the app, started from the scratch
  # install folder (the app itself is not launched, so no camera). Plus a worker in the engine folder.
  $script:sentinelPids += Start-Sentinel $InstallDir $AppExe
  $script:sentinelPids += Start-Sentinel $EngineDir
  Check ((Get-Process -Id $script:sentinelPids -ErrorAction SilentlyContinue).Count -eq 2) 'two sentinel processes running (app-named one in install dir, one in engine dir)'

  Uninstall-Test
  # The uninstaller removes the folder first and the shortcuts and registry entry after it, so wait for all of them.
  $gone = Wait-Until { (-not (Test-Path -LiteralPath $InstallDir)) -and ((@(Get-TestUninstallKey)).Count -eq 0) -and ((@(Get-TestShortcuts)).Count -eq 0) } 60
  Check (-not (Test-Path -LiteralPath $InstallDir)) 'install folder removed'
  Check ((@(Get-TestUninstallKey)).Count -eq 0) 'uninstall entry removed'
  Check ((@(Get-TestShortcuts)).Count -eq 0) 'desktop and start menu shortcuts removed'
  Check (-not (Test-Path -LiteralPath $EngineDir)) 'engine folder removed on uninstall'
  $alive = @(Get-Process -Id $script:sentinelPids -ErrorAction SilentlyContinue)
  Check ($alive.Count -eq 0) 'sentinel processes from the install and engine folders were stopped'
  Check ((Get-Content -LiteralPath (Join-Path $DataDir 'recordings-sentinel.txt') -ErrorAction SilentlyContinue) -eq 'keep me') 'user data kept on silent uninstall'
  if (-not $gone) { Write-Output '   (timed out waiting for the uninstaller to finish)' }
  Write-Output ''

  Write-Output '== 4. Update path: uninstall with --updated keeps engine and data'
  $code = Install-Test
  Check ($code -eq 0) "second silent install exit code is 0 (got $code)"
  New-Item -ItemType Directory -Force -Path $EngineDir | Out-Null
  Set-Content -LiteralPath (Join-Path $EngineDir 'engine-sentinel.bin') -Value 'keep on update' -Encoding ascii
  $script:sentinelPids += Start-Sentinel $EngineDir
  Uninstall-Test @('--updated')
  Check (-not (Test-Path -LiteralPath $InstallDir)) 'update-mode uninstall removed the old install folder'
  Check (Test-Path -LiteralPath (Join-Path $EngineDir 'engine-sentinel.bin')) 'engine folder kept during an in-place update'
  Check (Test-Path -LiteralPath (Join-Path $DataDir 'recordings-sentinel.txt')) 'user data kept during an in-place update'
  Write-Output ''
}
finally {
  # Clean up only the sandbox folders and processes this script created.
  foreach ($procId in $script:sentinelPids) { Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue }
  foreach ($d in @($EngineDir, $DataDir)) { if (Test-Path -LiteralPath $d) { Remove-Item -LiteralPath $d -Recurse -Force -ErrorAction SilentlyContinue } }

  Write-Output '== 5. Snapshot real state (after) and diff'
  $after = Get-State
  $diff = @(Compare-Object -ReferenceObject $before -DifferenceObject $after)
  Check ($diff.Count -eq 0) 'real install, real data, shortcuts and uninstall entries unchanged'
  foreach ($d in $diff) { Write-Output "   $($d.SideIndicator) $($d.InputObject)" }
  Write-Output ''
  Write-Output "RESULT: $($script:checks - $script:failures)/$($script:checks) checks passed"
}

if ($script:failures -gt 0) { exit 1 } else { exit 0 }
