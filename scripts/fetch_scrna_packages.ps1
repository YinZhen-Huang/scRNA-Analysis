param(
    [string]$Destination = "third_party/scrna_packages",
    [switch]$UpdateExisting
)

$ErrorActionPreference = "Stop"

$packages = @(
    @{ Name = "seurat"; Ecosystem = "r"; Category = "core"; Repo = "https://github.com/satijalab/seurat" },
    @{ Name = "seurat-object"; Ecosystem = "r"; Category = "core"; Repo = "https://github.com/satijalab/seurat-object" },
    @{ Name = "monocle3"; Ecosystem = "r"; Category = "trajectory"; Repo = "https://github.com/cole-trapnell-lab/monocle3" },
    @{ Name = "slingshot"; Ecosystem = "r"; Category = "trajectory"; Repo = "https://github.com/kstreet13/slingshot" },
    @{ Name = "SoupX"; Ecosystem = "r"; Category = "qc"; Repo = "https://github.com/constantAmateur/SoupX" },
    @{ Name = "DoubletFinder"; Ecosystem = "r"; Category = "qc"; Repo = "https://github.com/chris-mcginnis-ucsf/DoubletFinder" },
    @{ Name = "harmony"; Ecosystem = "r"; Category = "integration"; Repo = "https://github.com/immunogenomics/harmony" },
    @{ Name = "infercnv"; Ecosystem = "r"; Category = "cnv"; Repo = "https://github.com/broadinstitute/infercnv" },
    @{ Name = "copykat"; Ecosystem = "r"; Category = "cnv"; Repo = "https://github.com/navinlabcode/copykat" },
    @{ Name = "CellChat"; Ecosystem = "r"; Category = "communication"; Repo = "https://github.com/sqjin/CellChat" },
    @{ Name = "scater"; Ecosystem = "r"; Category = "qc"; Repo = "https://github.com/bioc/scater" },
    @{ Name = "scran"; Ecosystem = "r"; Category = "normalization"; Repo = "https://github.com/MarioniLab/scran" },
    @{ Name = "SingleR"; Ecosystem = "r"; Category = "annotation"; Repo = "https://github.com/SingleR-inc/SingleR" },
    @{ Name = "scanpy"; Ecosystem = "python"; Category = "core"; Repo = "https://github.com/scverse/scanpy" },
    @{ Name = "anndata"; Ecosystem = "python"; Category = "core"; Repo = "https://github.com/scverse/anndata" },
    @{ Name = "scvi-tools"; Ecosystem = "python"; Category = "modeling"; Repo = "https://github.com/scverse/scvi-tools" },
    @{ Name = "scvelo"; Ecosystem = "python"; Category = "velocity"; Repo = "https://github.com/theislab/scvelo" },
    @{ Name = "scrublet"; Ecosystem = "python"; Category = "qc"; Repo = "https://github.com/AllonKleinLab/scrublet" },
    @{ Name = "pySCENIC"; Ecosystem = "python"; Category = "regulatory-network"; Repo = "https://github.com/aertslab/pySCENIC" },
    @{ Name = "celltypist"; Ecosystem = "python"; Category = "annotation"; Repo = "https://github.com/Teichlab/celltypist" },
    @{ Name = "CellphoneDB"; Ecosystem = "python"; Category = "communication"; Repo = "https://github.com/ventolab/CellphoneDB" },
    @{ Name = "cellrank"; Ecosystem = "python"; Category = "fate-mapping"; Repo = "https://github.com/theislab/cellrank" }
)

$repoRoot = Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")
$destinationRoot = Join-Path $repoRoot $Destination
$reportPath = Join-Path $destinationRoot "download_report.tsv"

New-Item -ItemType Directory -Force -Path $destinationRoot | Out-Null

$results = New-Object System.Collections.Generic.List[object]

function Invoke-GitClone {
    param(
        [string]$Repo,
        [string]$TargetPath,
        [int]$Attempts = 3
    )

    for ($attempt = 1; $attempt -le $Attempts; $attempt++) {
        if (Test-Path -LiteralPath $TargetPath) {
            if (Test-Path -LiteralPath (Join-Path $TargetPath ".git")) {
                return $true
            }

            Remove-Item -LiteralPath $TargetPath -Recurse -Force
        }

        & git clone --depth 1 $Repo $TargetPath

        if (($LASTEXITCODE -eq 0) -and (Test-Path -LiteralPath (Join-Path $TargetPath ".git"))) {
            return $true
        }

        Start-Sleep -Seconds ([Math]::Min(5 * $attempt, 15))
    }

    return $false
}

function Invoke-GitPull {
    param([string]$TargetPath)

    & git -C $TargetPath pull --ff-only
    return (($LASTEXITCODE -eq 0) -and (Test-Path -LiteralPath (Join-Path $TargetPath ".git")))
}

foreach ($pkg in $packages) {
    $ecosystemRoot = Join-Path $destinationRoot $pkg.Ecosystem
    $targetPath = Join-Path $ecosystemRoot $pkg.Name

    New-Item -ItemType Directory -Force -Path $ecosystemRoot | Out-Null

    if (Test-Path -LiteralPath $targetPath) {
        if ($UpdateExisting -and (Test-Path -LiteralPath (Join-Path $targetPath ".git"))) {
            if (Invoke-GitPull -TargetPath $targetPath) {
                $results.Add([pscustomobject]@{
                    name = $pkg.Name
                    ecosystem = $pkg.Ecosystem
                    category = $pkg.Category
                    status = "updated"
                    repo = $pkg.Repo
                    path = $targetPath
                })
            } else {
                $results.Add([pscustomobject]@{
                    name = $pkg.Name
                    ecosystem = $pkg.Ecosystem
                    category = $pkg.Category
                    status = "update_failed"
                    repo = $pkg.Repo
                    path = $targetPath
                })
            }
        } elseif (-not (Test-Path -LiteralPath (Join-Path $targetPath ".git"))) {
            if (Invoke-GitClone -Repo $pkg.Repo -TargetPath $targetPath) {
                $results.Add([pscustomobject]@{
                    name = $pkg.Name
                    ecosystem = $pkg.Ecosystem
                    category = $pkg.Category
                    status = "cloned"
                    repo = $pkg.Repo
                    path = $targetPath
                })
            } else {
                $results.Add([pscustomobject]@{
                    name = $pkg.Name
                    ecosystem = $pkg.Ecosystem
                    category = $pkg.Category
                    status = "clone_failed"
                    repo = $pkg.Repo
                    path = $targetPath
                })
            }
        } else {
            $results.Add([pscustomobject]@{
                name = $pkg.Name
                ecosystem = $pkg.Ecosystem
                category = $pkg.Category
                status = "skipped_existing"
                repo = $pkg.Repo
                path = $targetPath
            })
        }

        continue
    }

    if (Invoke-GitClone -Repo $pkg.Repo -TargetPath $targetPath) {
        $results.Add([pscustomobject]@{
            name = $pkg.Name
            ecosystem = $pkg.Ecosystem
            category = $pkg.Category
            status = "cloned"
            repo = $pkg.Repo
            path = $targetPath
        })
    } else {
        $results.Add([pscustomobject]@{
            name = $pkg.Name
            ecosystem = $pkg.Ecosystem
            category = $pkg.Category
            status = "clone_failed"
            repo = $pkg.Repo
            path = $targetPath
        })
    }
}

$results |
    Sort-Object ecosystem, category, name |
    Export-Csv -Path $reportPath -Delimiter "`t" -NoTypeInformation

$results |
    Sort-Object ecosystem, category, name |
    Format-Table -AutoSize name, ecosystem, category, status, path
