param(
    [string]$Dataset = "johnsmith88/heart-disease-dataset"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force data/raw | Out-Null
Write-Host "Downloading $Dataset..."
curl.exe -L "https://www.kaggle.com/api/v1/datasets/download/$Dataset" -o heart.zip
tar -xf heart.zip -C data/raw
Remove-Item heart.zip
if (-not (Test-Path data/raw/heart.csv)) {
    throw "heart.csv was not produced. Configure Kaggle credentials or download manually."
}
