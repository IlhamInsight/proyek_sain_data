<#
.SYNOPSIS
    Sinkronisasi 3 folder deployment dari repo `proyek_sain_data` ke 3 repository deploy terpisah:
      1. klasifikasi-tutupan-lahan      (Port 8061)
      2. klasifikasi-suara              (Port 8054)
      3. klasifikasi-penataan-alas-kaki (Port 8068)

.EXAMPLE
    # Hanya menyalin file bersih ke folder staging (tanpa push ke GitHub)
    .\scripts\sync_deploy_repos.ps1

    # Menyalin, commit perubahan, dan push ke ke-3 repository GitHub
    .\scripts\sync_deploy_repos.ps1 -Push -CommitMessage "Update deploy terbaru"
#>
param(
    [string]$TargetRoot = (Join-Path (Split-Path (Split-Path $PSScriptRoot -Parent) -Parent) "deploy-repos"),
    [string]$GitHubUser = "IlhamInsight",
    [string]$Branch = "main",
    [string]$CommitMessage = "Sync deployment files from proyek_sain_data",
    [switch]$Push
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent

function Copy-FilteredItem {
    param(
        [string]$SourcePath,
        [string]$DestPath,
        [string[]]$ExcludeDirs = @("__pycache__", ".ipynb_checkpoints", ".git", "captures"),
        [string[]]$ExcludeExts = @(".pyc", ".pyo", ".pyd", ".ipynb")
    )
    if (-not (Test-Path $SourcePath)) {
        throw "Path sumber tidak ditemukan: $SourcePath"
    }
    $item = Get-Item $SourcePath -Force
    if (-not $item.PSIsContainer) {
        if ($ExcludeExts -contains $item.Extension.ToLowerInvariant()) { return }
        $parent = Split-Path $DestPath -Parent
        if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
        Copy-Item -Force $SourcePath $DestPath
        return
    }

    New-Item -ItemType Directory -Force -Path $DestPath | Out-Null
    foreach ($child in (Get-ChildItem $SourcePath -Force)) {
        if ($child.PSIsContainer) {
            if ($ExcludeDirs -contains $child.Name) { continue }
            Copy-FilteredItem -SourcePath $child.FullName -DestPath (Join-Path $DestPath $child.Name) -ExcludeDirs $ExcludeDirs -ExcludeExts $ExcludeExts
        } else {
            if ($ExcludeExts -contains $child.Extension.ToLowerInvariant()) { continue }
            Copy-Item -Force $child.FullName (Join-Path $DestPath $child.Name)
        }
    }
}

$BaseDeployGitIgnore = @"
# Python & Cache
__pycache__/
*.py[cod]
*`$py.class
.ipynb_checkpoints/
*.ipynb

# Environments, Secrets & SSL Certificates
.env
.env.*
*.env
!.env.example
!*.example.env
*.pem
*.key
*.crt
*.cert
.ssl_cert/
rapiin_ssl/
venv/
.venv/
env/

# Logs & OS Metadata
*.log
logs/
.DS_Store
Thumbs.db
desktop.ini
"@

$Targets = @(
    @{
        Name   = "klasifikasi-tutupan-lahan"
        Source = Join-Path $RepoRoot "src\3-tutupan_lahan\6-deployment"
        ExtraGitIgnore = "outputs/`n"
        Items  = @(
            @{ Rel = "app.py" },
            @{ Rel = "Dockerfile" },
            @{ Rel = "docker-compose.yml" },
            @{ Rel = ".dockerignore" },
            @{ Rel = "README.md" },
            @{ Rel = "requirements.txt" },
            @{ Rel = ".streamlit" },
            @{ Rel = "standalone_streamlit_app\models" },
            @{ Rel = "standalone_streamlit_app\prepared_data" },
            @{ Rel = "standalone_streamlit_app\sampling_geojson" }
        )
    },
    @{
        Name   = "klasifikasi-suara"
        Source = Join-Path $RepoRoot "src\4-pengolahan_suara\6-deploy"
        ExtraGitIgnore = "tmp/`ntemp/`n"
        Items  = @(
            @{ Rel = "app.py" },
            @{ Rel = "audio_features.py" },
            @{ Rel = "Dockerfile" },
            @{ Rel = "docker-compose.yml" },
            @{ Rel = ".dockerignore" },
            @{ Rel = "README.md" },
            @{ Rel = "requirements.txt" },
            @{ Rel = "models" },
            @{ Rel = "uji_deploy" }
        )
    },
    @{
        Name   = "klasifikasi-penataan-alas-kaki"
        Source = Join-Path $RepoRoot "src\5-klasifikasi_citra\6-deployment"
        ExtraGitIgnore = ".torch_cache/`ncaptures/`nmodul_iot/captures/`n"
        Items  = @(
            @{ Rel = "app.py" },
            @{ Rel = "ui_rapiin.py" },
            @{ Rel = "rapiin_logo.py" },
            @{ Rel = "ssl_helper.py" },
            @{ Rel = "feature_extraction.py" },
            @{ Rel = "feature_columns.json" },
            @{ Rel = "best_model.joblib" },
            @{ Rel = "scaler.joblib" },
            @{ Rel = "Dockerfile" },
            @{ Rel = "docker-compose.yml" },
            @{ Rel = ".dockerignore" },
            @{ Rel = "README.md" },
            @{ Rel = "requirements.txt" },
            @{ Rel = "modul_iot" }
        )
    }
)

New-Item -ItemType Directory -Force -Path $TargetRoot | Out-Null

foreach ($t in $Targets) {
    $name = $t.Name
    $dest = Join-Path $TargetRoot $name
    $remoteUrl = "https://github.com/$GitHubUser/$name.git"

    Write-Host "`n=== Sinkronisasi [$name] -> $dest ===" -ForegroundColor Cyan
    if (-not (Test-Path $dest)) {
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
    }

    # Bersihkan isi lama selain .git
    foreach ($existing in (Get-ChildItem $dest -Force)) {
        if ($existing.Name -eq ".git") { continue }
        Remove-Item -Recurse -Force $existing.FullName
    }

    # Salin aset runtime bersih
    foreach ($entry in $t.Items) {
        $srcItem = Join-Path $t.Source $entry.Rel
        $dstItem = Join-Path $dest $entry.Rel
        Copy-FilteredItem -SourcePath $srcItem -DestPath $dstItem
    }

    # Tulis .gitignore khusus repo deploy agar runtime/cache/secret di server tidak ikut ter-track
    $deployGitIgnorePath = Join-Path $dest ".gitignore"
    ($BaseDeployGitIgnore + "`n# Khusus layanan ini`n" + $t.ExtraGitIgnore) | Set-Content -Path $deployGitIgnorePath -Encoding utf8

    # Pastikan .git terinisialisasi pada folder deploy terpisah ini
    if (-not (Test-Path (Join-Path $dest ".git"))) {
        git -C $dest init -b $Branch | Out-Null
        git -C $dest remote add origin $remoteUrl
    } else {
        $curOrigin = (git -C $dest remote get-url origin 2>$null)
        if (-not $curOrigin) {
            git -C $dest remote add origin $remoteUrl
        } elseif ($curOrigin -ne $remoteUrl) {
            git -C $dest remote set-url origin $remoteUrl
        }
    }

    $sizeMb = [Math]::Round(
        ((Get-ChildItem $dest -Recurse -File -Force | Where-Object { $_.FullName -notmatch "\\\.git\\" } | Measure-Object -Property Length -Sum).Sum / 1MB),
        2
    )
    Write-Host "  Total ukuran file runtime: $sizeMb MB"
    Write-Host "  Remote origin            : $remoteUrl"

    git -C $dest add -A
    $pending = git -C $dest status --porcelain
    if ($pending) {
        if ($Push) {
            git -C $dest commit -m $CommitMessage
            if ($LASTEXITCODE -ne 0) { throw "git commit gagal untuk [$name]" }
            git -C $dest push -u origin $Branch
            if ($LASTEXITCODE -ne 0) { throw "git push gagal untuk [$name] ke $remoteUrl" }
            Write-Host "  Status                   : COMMIT & PUSHED ke $remoteUrl ($Branch)" -ForegroundColor Green
        } else {
            Write-Host "  Status                   : Siap commit & push (jalankan dengan -Push setelah repo GitHub dibuat)" -ForegroundColor Yellow
        }
    } elseif ($Push) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        $upstream = git -C $dest rev-parse --abbrev-ref --symbolic-full-name "@{u}" 2>$null
        $hasUpstream = ($LASTEXITCODE -eq 0) -and (-not [string]::IsNullOrWhiteSpace($upstream))
        $aheadCount = if ($hasUpstream) { git -C $dest rev-list --count "$upstream..HEAD" 2>$null } else { "1" }
        $ErrorActionPreference = $prevEap

        if (-not $hasUpstream -or [int]$aheadCount -gt 0) {
            git -C $dest push -u origin $Branch
            if ($LASTEXITCODE -ne 0) { throw "git push gagal untuk [$name] ke $remoteUrl" }
            Write-Host "  Status                   : PUSHED commit lokal ke $remoteUrl ($Branch)" -ForegroundColor Green
        } else {
            Write-Host "  Status                   : Sudah sinkron & up-to-date dengan GitHub" -ForegroundColor DarkGray
        }
    } else {
        Write-Host "  Status                   : Sudah tersalin lokal (tambahkan -Push untuk push ke GitHub)" -ForegroundColor DarkGray
    }
}

