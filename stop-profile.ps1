$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$targets = @('app.import_process.api.import_service:app', 'app.query_process.api.query_service:app')
$matches = @(Get-CimInstance Win32_Process | Where-Object {
    $_.ExecutablePath -eq $pythonPath -and $_.CommandLine -match '\s-m\s+uvicorn\s' -and
    ($_.CommandLine -like "*$($targets[0])*" -or $_.CommandLine -like "*$($targets[1])*")
})
foreach ($process in $matches) {
    Stop-Process -Id $process.ProcessId -ErrorAction Stop
    Write-Host "Stopped project service PID $($process.ProcessId)"
}
if ($matches.Count -eq 0) { Write-Host 'No matching project service is running.' }
