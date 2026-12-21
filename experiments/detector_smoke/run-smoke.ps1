$ErrorActionPreference = 'Stop'

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$datasetRoot = if ($env:NUSCENES_MINI_ROOT) {
    $env:NUSCENES_MINI_ROOT
} else {
    Join-Path $projectRoot 'data\raw\nuscenes'
}
$preRegistration = Join-Path $projectRoot 'reports\phase-1a-smoke-preregistration.md'
$expectedPreRegistrationHash = '6BDD8B53D6A9BBEACEE4A5A8C886C5E0AB1E30FB350E81337E4883AE2B4E79E8'
$imageName = 'doppler-openpcdet-smoke:2026-12-18'
$checkpointDirectory = Join-Path $PSScriptRoot 'checkpoints'
$checkpointPath = Join-Path $checkpointDirectory 'pointpillar-multihead-nuscenes.pth'
$checkpointUrl = 'https://drive.google.com/file/d/1p-501mTWsq0G9RzroTWSXreIMyTUUpBM/view?usp=sharing'

if (-not $datasetRoot -or -not (Test-Path -LiteralPath $datasetRoot)) {
    throw 'Set NUSCENES_MINI_ROOT to the separately stored nuScenes mini dataset root.'
}
if (-not (Test-Path -LiteralPath $preRegistration)) {
    throw 'Detector smoke-test preregistration is missing.'
}
$actualPreRegistrationHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $preRegistration).Hash
if ($actualPreRegistrationHash -ne $expectedPreRegistrationHash) {
    throw 'Detector smoke-test preregistration hash changed. Freeze a new protocol before proceeding.'
}

docker build `
    --file (Join-Path $PSScriptRoot 'Dockerfile') `
    --tag $imageName `
    $PSScriptRoot
if ($LASTEXITCODE -ne 0) {
    throw 'Building the isolated OpenPCDet image failed.'
}

New-Item -ItemType Directory -Force -Path $checkpointDirectory | Out-Null
if (-not (Test-Path -LiteralPath $checkpointPath)) {
    docker run --rm `
        --mount "type=bind,source=$checkpointDirectory,target=/checkpoints" `
        $imageName `
        gdown --fuzzy $checkpointUrl --output /checkpoints/pointpillar-multihead-nuscenes.pth
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $checkpointPath)) {
        throw 'Official PointPillar checkpoint download failed.'
    }
}

$commonDockerArgs = @(
    'run', '--rm', '--gpus', 'all',
    '--mount', "type=bind,source=$projectRoot,target=/workspace",
    '--mount', "type=bind,source=$datasetRoot,target=/nuscenes,readonly",
    '--workdir', '/opt/OpenPCDet/tools',
    $imageName,
    'python3.8',
    '/workspace/experiments/detector_smoke/openpcdet_smoke.py',
    '--dataset-root', '/nuscenes',
    '--checkpoint', '/workspace/experiments/detector_smoke/checkpoints/pointpillar-multihead-nuscenes.pth'
)

$fp16Log = Join-Path $projectRoot 'reports\phase1a-real-frame-smoke-fp16.log'
$fp16Args = $commonDockerArgs + @(
    '--sweeps', '10',
    '--precision', 'fp16',
    '--output', '/workspace/reports/phase1a-real-frame-smoke-fp16.json'
)
& docker @fp16Args 2>&1 | Tee-Object -FilePath $fp16Log
$fp16ExitCode = $LASTEXITCODE
if ($fp16ExitCode -eq 0) {
    exit 0
}

$fp16Error = Join-Path $projectRoot 'reports\phase1a-real-frame-smoke-fp16-error.txt'
Copy-Item -LiteralPath $fp16Log -Destination $fp16Error -Force
$fp16FailureText = Get-Content -LiteralPath $fp16Log -Raw
if ($fp16FailureText -notmatch "(?i)(not implemented for ['`"]?half|not supported.*(half|fp16)|unsupported.*(half|fp16)|(half|fp16).*(not supported|unsupported))") {
    throw "FP16 failed for a non-precision reason (exit code $fp16ExitCode); error recorded at $fp16Error. Stopping without an FP32 retry."
}
Write-Host "FP16 operator support failure recorded. Trying the pre-registered FP32 fallback."

$fp32Log = Join-Path $projectRoot 'reports\phase1a-real-frame-smoke-fp32.log'
$fp32Args = $commonDockerArgs + @(
    '--sweeps', '10',
    '--precision', 'fp32',
    '--output', '/workspace/reports/phase1a-real-frame-smoke-fp32.json'
)
& docker @fp32Args 2>&1 | Tee-Object -FilePath $fp32Log
if ($LASTEXITCODE -ne 0) {
    throw 'The pre-registered FP32 fallback also failed.'
}
