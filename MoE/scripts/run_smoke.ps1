param(
    [Parameter(Mandatory=$true)][string]$Name,
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$OutDir,
    [string]$Exe = "D:\Dev\Luonnotar\Luonnotar\MoE\vendor\llama-build-vulkan\bin\llama-completion.exe",
    [string]$VulkanBin = "C:\VulkanSDK\1.4.363.0\Bin",
    [int]$Context = 4096,
    [int]$Predict = 64,
    [int]$Threads = 8,
    [string]$Prompt = "你好",
    [string]$PromptFile = ""
)

$ErrorActionPreference = 'Stop'
$OutDir = [IO.Path]::GetFullPath($OutDir)
if ($PromptFile) { $PromptFile = [IO.Path]::GetFullPath($PromptFile) }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:PATH = "$VulkanBin;$env:PATH"

$arguments = @(
    '-m', $Model,
    '-c', "$Context",
    '-t', "$Threads",
    '-n', "$Predict",
    '--temp', '0',
    '--top-p', '1',
    '--seed', '1'
)
if ($PromptFile) {
    $arguments += @('-no-cnv', '--no-display-prompt', '-f', $PromptFile)
} else {
    $arguments += @(
        '--jinja', '--single-turn', '--no-display-prompt',
        '--reasoning-effort', 'off', '-rea', 'off', '-p', $Prompt
    )
}

$psi = [System.Diagnostics.ProcessStartInfo]::new()
$psi.FileName = $Exe
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.CreateNoWindow = $true
$psi.WorkingDirectory = Split-Path -Parent $Exe
foreach ($a in $arguments) { [void]$psi.ArgumentList.Add([string]$a) }

$p = [System.Diagnostics.Process]::new()
$p.StartInfo = $psi
$started = Get-Date
$sw = [System.Diagnostics.Stopwatch]::StartNew()
[void]$p.Start()
$stdoutTask = $p.StandardOutput.ReadToEndAsync()
$stderrTask = $p.StandardError.ReadToEndAsync()
$peakRam = 0L
$peakGpuDedicated = 0.0
$peakGpuShared = 0.0
while (-not $p.HasExited) {
    try {
        $p.Refresh()
        if ($p.WorkingSet64 -gt $peakRam) { $peakRam = $p.WorkingSet64 }
    } catch { }
    try {
        $cs = Get-Counter '\GPU Process Memory(*)\Dedicated Usage', '\GPU Process Memory(*)\Shared Usage' -ErrorAction Stop
        foreach ($sample in $cs.CounterSamples) {
            if ($sample.InstanceName -match "pid_$($p.Id)_") {
                if ($sample.Path -match 'Dedicated') {
                    if ($sample.CookedValue -gt $peakGpuDedicated) { $peakGpuDedicated = $sample.CookedValue }
                } else {
                    if ($sample.CookedValue -gt $peakGpuShared) { $peakGpuShared = $sample.CookedValue }
                }
            }
        }
    } catch { }
    Start-Sleep -Milliseconds 500
}
$p.WaitForExit()
$sw.Stop()
$finished = Get-Date
$stdout = $stdoutTask.Result
$stderr = $stderrTask.Result
$outFile = Join-Path $OutDir "$Name.stdout.log"
$errFile = Join-Path $OutDir "$Name.stderr.log"
[IO.File]::WriteAllText($outFile, $stdout, [Text.UTF8Encoding]::new($false))
[IO.File]::WriteAllText($errFile, $stderr, [Text.UTF8Encoding]::new($false))
$result = [ordered]@{
    name = $Name
    model = $Model
    exe = $Exe
    arguments = $arguments
    context = $Context
    predict_limit = $Predict
    threads = $Threads
    prompt = $Prompt
    prompt_file = $PromptFile
    started_at = $started.ToString('o')
    finished_at = $finished.ToString('o')
    wall_seconds = [math]::Round($sw.Elapsed.TotalSeconds, 3)
    exit_code = $p.ExitCode
    peak_sampled_working_set_bytes = $peakRam
    peak_sampled_gpu_dedicated_bytes = [math]::Round($peakGpuDedicated)
    peak_sampled_gpu_shared_bytes = [math]::Round($peakGpuShared)
    stdout_log = $outFile
    stderr_log = $errFile
}
$result | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $OutDir "$Name.result.json") -Encoding utf8
$result | ConvertTo-Json -Depth 5
exit $p.ExitCode
