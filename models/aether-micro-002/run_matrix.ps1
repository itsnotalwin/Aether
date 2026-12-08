$ErrorActionPreference = 'Continue'
$here = 'C:\Users\Operations 3\Music\aether\aether-repo\models\aether-micro-002'
Set-Location $here
$py = 'py'
$jobs = @(
  @('micro2', 0), @('micro2', 1), @('micro2', 2),
  @('conv_pm', 0), @('conv_pm', 1), @('conv_pm', 2),
  @('gru_pm', 0), @('gru_pm', 1), @('gru_pm', 2),
  @('transformer_pm', 0), @('transformer_pm', 1), @('transformer_pm', 2)
)
foreach ($j in $jobs) {
  $arch = $j[0]; $seed = $j[1]
  $out = "results/runs/${arch}_seed${seed}"
  if (Test-Path "$out/summary.json") { Write-Host "SKIP $arch seed$seed (summary exists)"; continue }
  Write-Host "RUN $arch seed$seed $(Get-Date -Format o)"
  & $py -3 src/train.py --arch $arch --seed $seed --prefer-cache --out $out *>&1 | Out-File -Append -Encoding utf8 "results/train_${arch}_seed${seed}.log"
  Write-Host "DONE $arch seed$seed exit=$LASTEXITCODE $(Get-Date -Format o)"
}
foreach ($j in @(@('micro1',0),@('micro1',1),@('micro1',2),@('gru1',0),@('gru1',1),@('gru1',2))) {
  $arch = $j[0]; $seed = $j[1]
  $out = "results/runs/${arch}_seed${seed}"
  if (Test-Path "$out/summary.json") { Write-Host "SKIP $arch seed$seed (summary exists)"; continue }
  Write-Host "RUN $arch seed$seed (1M) $(Get-Date -Format o)"
  & $py -3 src/train.py --arch $arch --seed $seed --prefer-cache --train-bytes 1000000 --milestones 1000000 --out $out *>&1 | Out-File -Append -Encoding utf8 "results/train_${arch}_seed${seed}.log"
  Write-Host "DONE $arch seed$seed exit=$LASTEXITCODE $(Get-Date -Format o)"
}
Write-Host "MATRIX COMPLETE $(Get-Date -Format o)"
