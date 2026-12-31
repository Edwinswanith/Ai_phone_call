<#
Runs Mira's phone line in Windows Task Scheduler, so it does not stop when a terminal, an editor or Claude closes.

  .\run_mira.ps1 status
  .\run_mira.ps1 start -Voice 3.8-lite     # 3.1, 3.8-flash, 3.8-lite, jessica or priya
  .\run_mira.ps1 stop
  .\run_mira.ps1 selftest                  # tries the method with a harmless program. Mira stays off

It never edits .env and never contacts Plivo. Each start gets a new public address, so the Plivo number must then be pointed at it.
Nothing starts by itself when Windows starts. The line stops if you sign out, shut down or let the computer sleep.
#>
param(
    [Parameter(Position = 0)][ValidateSet('status', 'start', 'stop', 'selftest', 'part')][string]$Command = 'status',
    [ValidateSet('', '3.1', '3.8-flash', '3.8-lite', 'jessica', 'priya')][string]$Voice = '',
    [ValidateSet('', 'Tunnel', 'Server', 'Gateway', 'SelfTest')][string]$Part = '',
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$Tools = [IO.Path]::GetFullPath("$Here\..\..\backend")
$Python = "$Tools\.venv-phase2\Scripts\python.exe"
$Keep = "$Here\mira-run.local"
$State = "$Keep\state.json"
$Voices = @{
    '3.1' = @('gemini', 'gemini-3.1-flash-tts-preview'); '3.8-flash' = @('gemini', 'gemini-3.8-flash-tts')
    '3.8-lite' = @('gemini', 'gemini-3.8-flash-lite-tts'); 'jessica' = @('elevenlabs', ''); 'priya' = @('deepgram', '')
}

function Set-MiraVoice([string]$Name) {
    $env:MIRA_VOICE_ENGINE = $Voices[$Name][0]
    if ($Voices[$Name][1]) { $env:MIRA_GEMINI_TTS_MODEL = $Voices[$Name][1] }
}

function Test-Port([int]$Port) { [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) }

function Get-Status([string]$Url, [string]$Method = 'GET') {
    $arguments = @('-s', '-o', 'NUL', '-m', '10', '-w', '%{http_code}')
    # A new public address can take minutes to appear, and longer at the internet provider, so ask Cloudflare for it.
    if ($Url.StartsWith('https')) { $arguments += @('--doh-url', 'https://1.1.1.1/dns-query') }
    if ($Method -eq 'POST') { $arguments += @('-d', 'CallUUID=x') }
    & curl.exe @arguments $Url
}

function Wait-Until([scriptblock]$Ready, [int]$Seconds) {
    $end = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $end) { if (& $Ready) { return $true }; Start-Sleep -Milliseconds 700 }
    return $false
}

function Start-Part([string]$Name) {
    $action = New-ScheduledTaskAction -Execute 'powershell.exe' -WorkingDirectory $Here -Argument (
        "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$PSCommandPath`" part -Part $Name")
    # Without these, Windows stops a task after three days or on battery power.
    $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName "Mira-$Name" -Action $action -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName "Mira-$Name"
}

function Stop-Part([string]$Name) {
    # Stopping a task leaves the programs it started running, so end those first: the loop, then its program.
    $running = Get-CimInstance Win32_Process -Filter "Name='powershell.exe' OR Name='cmd.exe'" | Where-Object {
        $_.CommandLine -and ($_.CommandLine.EndsWith("$PSCommandPath`" part -Part $Name") -or $_.CommandLine.Contains("$Keep\$Name.log")) }
    foreach ($process in $running | Sort-Object Name -Descending) {
        if (Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue) { & taskkill.exe /T /F /PID $process.ProcessId | Out-Null }
    }
    if (Get-ScheduledTask -TaskName "Mira-$Name" -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName "Mira-$Name"
        Unregister-ScheduledTask -TaskName "Mira-$Name" -Confirm:$false
    }
}

function Invoke-Part([string]$Name) {
    $again = $true
    switch ($Name) {
        'Tunnel' {
            $line = "`"$Tools\runtime.local\cloudflared-windows-amd64.exe`" tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:8081"
            $again = $false  # A new tunnel has a new address, which Plivo would not know.
        }
        'Gateway' { $line = "`"$Tools\runtime.local\caddy.exe`" run --config `"$Here\Caddyfile.mira`" --adapter caddyfile" }
        'SelfTest' { $line = "`"$Python`" -B -m http.server 8799 --bind 127.0.0.1 --directory `"$Keep\empty`"" }
        'Server' {
            $now = Get-Content $State -Raw | ConvertFrom-Json
            Set-MiraVoice $now.voice
            $env:MIRA_PUBLIC_BASE_URL = "https://$($now.address)"
            $env:MIRA_PUBLIC_WS_URL = "wss://$($now.address)"
            $env:MIRA_INBOUND_ENABLED = 'true'
            $env:MIRA_INBOUND_ROUTING_APPROVED = 'true'
            $env:DASHBOARD_ORIGINS = 'http://localhost:5173,http://127.0.0.1:5173,http://localhost:5180,http://127.0.0.1:5180'
            $line = "`"$Python`" -B -m uvicorn app.main:app --host 127.0.0.1 --port 8000"
        }
    }
    do {  # After a crash, the same part starts again. "stop" ends the task, and this loop with it.
        & cmd.exe /d /c "`"$line >> `"$Keep\$Name.log`" 2>&1`""
        Start-Sleep -Seconds 5
    } while ($again)
}

function Show-Status {
    foreach ($name in 'Tunnel', 'Server', 'Gateway') {
        $task = Get-ScheduledTask -TaskName "Mira-$name" -ErrorAction SilentlyContinue
        "{0,-8} {1}" -f $name, $(if ($task) { $task.State } else { 'Off' })
    }
    "Server on this computer: $(if ((Test-Port 8000) -and (Get-Status 'http://127.0.0.1:8000/api/health') -eq '200') { 'working' } else { 'not running' })"
    if ((Test-Path $State) -and (Get-ScheduledTask -TaskName 'Mira-Server' -ErrorAction SilentlyContinue)) {
        $now = Get-Content $State -Raw | ConvertFrom-Json
        $code = Get-Status "https://$($now.address)/api/telephony/plivo/mira/answer" 'POST'
        "Voice: $($now.voice)"
        "Public link: $(if ($code -eq '403') { 'working, and refuses strangers' } else { "problem ($code)" })"
        "Plivo answer address: https://$($now.address)/api/telephony/plivo/mira/answer"
        "Plivo hangup address: https://$($now.address)/api/telephony/plivo/mira/hangup"
    }
}

New-Item -ItemType Directory -Force "$Keep\empty" | Out-Null
Set-Location $Here
switch ($Command) {
    'part' { Invoke-Part $Part }
    'status' { Show-Status }
    'stop' {
        if (-not $Force -and (Get-NetTCPConnection -LocalPort 8000 -State Established -ErrorAction SilentlyContinue)) {
            throw 'Someone is connected, perhaps on a call. Try again later, or add -Force.'
        }
        'Gateway', 'Server', 'Tunnel' | ForEach-Object { Stop-Part $_ }
        Show-Status
    }
    'start' {
        if (-not $Voice) { throw 'Choose a voice, for example: .\run_mira.ps1 start -Voice 3.8-lite' }
        if ((Test-Port 8000) -or (Test-Port 8081)) { throw 'Mira, or another program, already uses port 8000 or 8081. Nothing was changed.' }
        Set-MiraVoice $Voice
        $loaded = & $Python -B -c 'from app.config import Settings; s = Settings(); print(s.mira_voice_engine, s.mira_gemini_tts_model)'
        if ($LASTEXITCODE -or "$loaded".Split()[0] -ne $Voices[$Voice][0] -or ($Voices[$Voice][1] -and "$loaded".Split()[1] -ne $Voices[$Voice][1])) {
            throw 'The settings did not load with that voice. Nothing was started.'
        }
        try {
            Remove-Item "$Keep\Tunnel.log" -ErrorAction SilentlyContinue
            Start-Part 'Tunnel'
            $found = { if (Test-Path "$Keep\Tunnel.log") {
                $script:Address = [regex]::Match("$(Get-Content "$Keep\Tunnel.log" -Raw)", 'https://([a-z0-9-]+\.trycloudflare\.com)').Groups[1].Value }
                [bool]$script:Address }
            if (-not (Wait-Until $found 40)) { throw 'The public link did not open.' }
            @{ address = $script:Address; voice = $Voice } | ConvertTo-Json | Out-File $State -Encoding ascii
            Start-Part 'Server'
            if (-not (Wait-Until { (Get-Status 'http://127.0.0.1:8000/api/health') -eq '200' } 60)) { throw "The server did not start. See $Keep\Server.log" }
            Start-Part 'Gateway'
            'Waiting for the public link. This can take up to 15 minutes.'
            if (-not (Wait-Until { (Get-Status "https://$($script:Address)/api/telephony/plivo/mira/answer" 'POST') -eq '403' } 900)) {
                throw 'The public link does not reach the server.' }
        } catch {
            'Gateway', 'Server', 'Tunnel' | ForEach-Object { Stop-Part $_ }
            throw
        }
        Show-Status
        'Calls arrive only after the Plivo number points to the two addresses above.'
    }
    'selftest' {
        if (Test-Port 8799) { throw 'Port 8799 is in use.' }
        try {
            Start-Part 'SelfTest'
            if (-not (Wait-Until { (Get-Status 'http://127.0.0.1:8799/') -eq '200' } 30)) { throw 'The test program did not start.' }
            $id = (Get-NetTCPConnection -LocalPort 8799 -State Listen)[0].OwningProcess
            $chain = @()
            while ($id) {
                $process = Get-CimInstance Win32_Process -Filter "ProcessId=$id"
                if (-not $process) { break }
                $chain += $process.Name
                $id = $process.ParentProcessId
            }
            "Started by: $($chain -join ' <- ')"
            if ($chain -notcontains 'svchost.exe' -or $chain -match 'claude|cursor|bash') { throw 'It still depends on this window.' }
        } finally { Stop-Part 'SelfTest' }
        if (-not (Wait-Until { -not (Test-Port 8799) } 10)) { throw 'The test program did not stop.' }
        'Self-test passed: it runs under Windows, not under this window, and it stops cleanly.'
    }
}
