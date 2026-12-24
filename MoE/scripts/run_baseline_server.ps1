param(
    [Parameter(Mandatory=$true)][ValidateSet("qwen4-35b-a3b", "mistral-5-nano")][string]$ModelKey,
    [int]$Context = 4096,
    [int]$Port = 18085,
    [int]$Threads = 8,
    [string]$LogDir = "D:\Dev\Luonnotar\Luonnotar\MoE\vendor",
    [double]$MinFreeGiB = 6.0,
    [double]$AbortBelowGiB = 2.0,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$bin = Join-Path $repo 'vendor\llama-build-vulkan\bin'
$exe = Join-Path $bin 'llama-server.exe'
$profile = @{
    'qwen4-35b-a3b' = @{
        model = 'D:\Dev\Luonnotar\library-qwen4-35b-a3b-q4_K_M\model-daea797ee6a0.gguf'
        extra = @()
    }
    'mistral-5-nano' = @{
        model = 'D:\Dev\Luonnotar\library-mistral-5-nano-95b-a7b-q4_K_M\model-958508076de8.gguf'
        extra = @(
            '--chat-template-file', (Join-Path $repo 'bench\templates\mistral_text_only.jinja'),
            '--reasoning-format', 'deepseek'
        )
    }
}
if (-not (Test-Path -LiteralPath $exe)) { throw "missing local baseline executable: $exe" }
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$running = @(Get-Process -Name llama-server -ErrorAction SilentlyContinue)
if ($running.Count -gt 0) {
    throw "refusing to start: llama-server already running (pid=$($running.Id -join ',')); stop it and wait for memory/GPU cleanup first"
}
$listener = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($listener) { throw "refusing to start: port $Port is still listening (pid=$($listener.OwningProcess -join ','))" }
$freeGiB = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
if ($freeGiB -lt $MinFreeGiB) {
    throw ("refusing to start: free physical RAM {0:F2} GiB < guard {1:F2} GiB" -f $freeGiB, $MinFreeGiB)
}
Write-Output ("memory_guard free_before_gib={0:F2}" -f $freeGiB)
$env:PATH = "C:\VulkanSDK\1.4.363.0\Bin;$env:PATH"
$name = "$ModelKey-$Context"
$out = Join-Path $LogDir "server-$name.out.log"
$err = Join-Path $LogDir "server-$name.err.log"
$pidFile = Join-Path $LogDir "server-$name.pid"
$args = @('-m', $profile[$ModelKey].model, '-c', "$Context", '-t', "$Threads",
          '--parallel', '1', '--host', '127.0.0.1', '--port', "$Port", '--no-webui') +
        [string[]]$profile[$ModelKey].extra + [string[]]$ExtraArgs
$p = Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory $bin `
    -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
$p.Id | Set-Content -LiteralPath $pidFile -Encoding ascii
$ok = $false
for ($i = 0; $i -lt 240; $i++) {
    Start-Sleep -Seconds 1
    if ($p.HasExited) { break }
    $freeNow = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
    if ($freeNow -lt $AbortBelowGiB) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        throw ("memory guard tripped while loading: free RAM {0:F2} GiB < {1:F2} GiB; server stopped" -f $freeNow, $AbortBelowGiB)
    }
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        if ($r.status -eq 'ok') { $ok = $true; break }
    } catch { }
}
$freeAfter = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
Write-Output ("pid={0} health={1} elapsed_s={2} port={3} free_after_gib={4:F2} log={5}" -f $p.Id, $ok, $i, $Port, $freeAfter, $err)
if (-not $ok) {
    Get-Content -LiteralPath $err -Tail 15 -Encoding utf8 -ErrorAction SilentlyContinue
    exit 1
}
