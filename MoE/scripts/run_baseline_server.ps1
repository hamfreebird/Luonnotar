param(
    [Parameter(Mandatory=$true)][ValidateSet("qwen4-35b-a3b", "mistral-5-nano")][string]$ModelKey,
    [int]$Context = 4096,
    [int]$Port = 18085,
    [int]$Threads = 8,
    [string]$LogDir = "D:\Dev\Luonnotar\Luonnotar\MoE\vendor",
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
    try {
        $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        if ($r.status -eq 'ok') { $ok = $true; break }
    } catch { }
}
Write-Output "pid=$($p.Id) health=$ok elapsed_s=$i port=$Port log=$err"
if (-not $ok) {
    Get-Content -LiteralPath $err -Tail 15 -Encoding utf8 -ErrorAction SilentlyContinue
    exit 1
}
