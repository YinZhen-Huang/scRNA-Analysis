param(
    [string]$Root = "D:\14090\agent_packages"
)

$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $Root | Out-Null

$repos = @(
    @{
        Name = "nature-skills"
        Url = "https://github.com/Yuan1z0825/nature-skills.git"
        Path = Join-Path $Root "nature-skills"
    }
)

foreach ($repo in $repos) {
    if (Test-Path (Join-Path $repo.Path ".git")) {
        git -C $repo.Path pull --ff-only
    } else {
        git clone $repo.Url $repo.Path
    }
}

Write-Host "Agent package sync finished under $Root"
