# Restart Lip Recorder safely and prove no recordings were lost.
# Closes ONLY this project's Electron, relaunches it, and compares take counts before and after.
$r = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $r 'node_modules\electron\dist\electron.exe'

function Count-Takes { (Get-ChildItem (Join-Path $r 'profiles'), (Join-Path $r 'data') -Recurse -Filter '*.webm' -ErrorAction SilentlyContinue | Measure-Object).Count }
$before = Count-Takes

Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -eq $exe } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2
Start-Process -FilePath $exe -ArgumentList '.' -WorkingDirectory $r -RedirectStandardOutput "$env:TEMP\lip-out.log" -RedirectStandardError "$env:TEMP\lip-err.log"
Start-Sleep -Seconds 7

$after = Count-Takes
$up = (Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -eq $exe } | Measure-Object).Count
$errs = Get-Content "$env:TEMP\lip-err.log" -ErrorAction SilentlyContinue | Select-Object -Last 3
"takes before: $before, after: $after  ->  " + $(if ($before -eq $after) { 'OK, nothing lost' } else { 'MISMATCH, restore from backups\' })
"app processes running: $up"
if ($errs) { "stderr: $errs" }
