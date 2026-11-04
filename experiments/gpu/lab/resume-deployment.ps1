param([int]$WaitSeconds = 3600)
$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$runDir = Join-Path $projectRoot 'experiments/gpu/runs'
$statusPath = Join-Path $runDir 'lab-resume-status.json'
$sshArgs = @('-F','none','-i','C:/Users/86157/.ssh/id_ed25519','-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','ConnectTimeout=8')
$labHost = 'sunjh@192.168.2.241'
$labBase = '/data/sunjh/example2skill/lab-direct-v1'
function Save-Status($phase, $detail) {
    @{phase=$phase;detail=$detail;updated_at=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding UTF8
}
function Remote($command) {
    $reply = & ssh @sshArgs $labHost $command 2>&1
    if ($LASTEXITCODE -ne 0) { throw "Remote command failed: $command" }
    return $reply
}
try {
    $until = (Get-Date).AddSeconds($WaitSeconds)
    Save-Status 'waiting_for_ssh' 'Waiting for laboratory OpenVPN route; no experiment launched.'
    while ($true) {
        $ErrorActionPreference = 'Continue'
        & ssh @sshArgs $labHost 'true' *> $null
        $probeExit = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        if ($probeExit -eq 0) { break }
        if ((Get-Date) -ge $until) { throw 'SSH recovery wait expired' }
        Start-Sleep -Seconds 20
    }
    # Never overwrite a running or previously started experiment.
    Remote "test ! -d $labBase/runs" | Out-Null
    Save-Status 'deploying' 'SSH recovered; installing latest reviewed Conv2D bundle.'
    Remote "mkdir -p $labBase/setup $labBase/private; chmod 700 $labBase/private" | Out-Null
    $files = @((Join-Path $runDir 'lab-direct-bundle-v2.tar.gz'),
               (Join-Path $PSScriptRoot 'Dockerfile'), (Join-Path $PSScriptRoot 'build.sh'), (Join-Path $PSScriptRoot 'start.sh'))
    & scp @sshArgs @files "${labHost}:$labBase/setup/"
    if ($LASTEXITCODE -ne 0) { throw 'Bundle transfer failed' }
    & scp @sshArgs (Join-Path $projectRoot 'experiments/gpu/.env') "${labHost}:$labBase/private/models.env"
    if ($LASTEXITCODE -ne 0) { throw 'Private configuration transfer failed' }
    Remote "chmod 600 $labBase/private/models.env; tar -xzf $labBase/setup/lab-direct-bundle-v2.tar.gz -C $labBase" | Out-Null
    # Re-establish our loopback-only API forward. No passwords or keys in argv.
    $forwardArgs = @('-F','none','-N','-i','C:/Users/86157/.ssh/id_ed25519','-o','IdentitiesOnly=yes',
                     '-o','BatchMode=yes','-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=30',
                     '-o','ServerAliveCountMax=3','-R','127.0.0.1:18083:10.103.10.157:3100',$labHost)
    $forward = Start-Process -FilePath ssh -ArgumentList $forwardArgs -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $runDir 'lab-api-forward-resume.log') `
        -RedirectStandardError (Join-Path $runDir 'lab-api-forward-resume.err.log')
    $forward.Id | Set-Content (Join-Path $runDir 'lab-api-forward.pid')
    Start-Sleep -Seconds 3
    if ($forward.HasExited) { throw 'API forward could not start; inspect forward log' }
    Remote "if ! test -s $labBase/setup/image-id.txt; then if ! tmux has-session -t e2s-lab-build 2>/dev/null; then tmux new-session -d -s e2s-lab-build bash $labBase/setup/build.sh; fi; fi" | Out-Null
    Remote "tmux new-session -d -s e2s-lab-direct bash $labBase/setup/start.sh" | Out-Null
    Save-Status 'background_pipeline_started' 'tmux e2s-lab-direct: build, native probes, controls, direct-Skill rounds. Inspect remote status.json for actual stage/results.'
} catch {
    Save-Status 'blocked' $_.Exception.Message
    exit 1
}
