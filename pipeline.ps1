# Check, pause or resume the Addendum A baseline pipeline (PROTOCOL_ADDENDUM_A.md, change 8).
#
#   powershell -ExecutionPolicy Bypass -File pipeline.ps1 status   is it running, and the last log lines
#   powershell -ExecutionPolicy Bypass -File pipeline.ps1 pause    stop at the next save point (usually a few minutes)
#   powershell -ExecutionPolicy Bypass -File pipeline.ps1 stop     stop now; only work since the last save point is lost
#   powershell -ExecutionPolicy Bypass -File pipeline.ps1 resume   continue in the background from the saved work
#
# Putting the laptop to sleep or hibernating it also pauses the run, with nothing lost; it continues on waking.
param([ValidateSet('status', 'pause', 'stop', 'resume')][string]$Command = 'status')

$exp = $PSScriptRoot
$log = Join-Path $exp 'results\addendum_run_log.txt'
$pidFile = Join-Path $exp 'results\pipeline.pid'
$pauseFile = Join-Path $exp 'PAUSE'

function Get-PipelineProcess {
    if (-not (Test-Path $pidFile)) { return $null }
    $p = Get-Process -Id ([int](Get-Content $pidFile)) -ErrorAction SilentlyContinue
    if ($p -and $p.ProcessName -like 'python*') { return $p }
    return $null
}

switch ($Command) {
    'status' {
        $p = Get-PipelineProcess
        if ($p) { "Running (process $($p.Id), started $($p.StartTime))." } else { 'Not running.' }
        if ($p -and -not ($p.Threads | Where-Object { $_.ThreadState -ne 'Wait' -or $_.WaitReason -ne 'Suspended' })) {
            # Seen on 2026-12-16 when the run was started from an automated tool's shell, which froze it on exit.
            'WARNING: every thread of the run is suspended, so it is making no progress. Run "pipeline.ps1 stop",'
            'then "pipeline.ps1 resume" from your own PowerShell window. Work saved so far is kept.'
        }
        if (Test-Path $pauseFile) { 'A PAUSE file is present: the run stops at its next save point.' }
        ''
        'Last log lines:'
        Get-Content $log -Tail 6
    }
    'pause' {
        $p = Get-PipelineProcess
        if (-not $p) { 'Not running; nothing to pause.'; break }
        $cmd = (Get-CimInstance Win32_Process -Filter "ProcessId=$($p.Id)").CommandLine
        if ($cmd -like '*--from-test*') {
            'This run was started before pause support existed and keeps no save points; stopping it now loses'
            'the whole task in progress. Put the laptop to sleep or hibernate it instead: nothing is lost.'
            break
        }
        New-Item -ItemType File -Path $pauseFile -Force | Out-Null
        'PAUSE file created. The run stops at its next save point: a few minutes during the rerankers,'
        'up to about 25 minutes during S9 on T2. Check with: pipeline.ps1 status'
    }
    'stop' {
        $p = Get-PipelineProcess
        if ($p) { Stop-Process -Id $p.Id; "Stopped process $($p.Id). Work saved before its last save point is kept." }
        else { 'Not running.' }
    }
    'resume' {
        if (Get-PipelineProcess) { 'Already running.'; break }
        Remove-Item $pauseFile -ErrorAction SilentlyContinue
        $env:HF_HUB_OFFLINE = '1'
        $out = Join-Path $exp ('results\pipeline_stdout_{0}.txt' -f (Get-Date -Format 'yyyyMMdd_HHmm'))
        $err = $out -replace '\.txt$', '_err.txt'
        Start-Process -FilePath (Join-Path $exp '.venv\Scripts\python.exe') `
            -ArgumentList 'src\run_addendum_pipeline.py', '--resume' -WorkingDirectory $exp `
            -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden
        "Resumed in the background. Output: $out (errors and progress bars: $err)"
    }
}
