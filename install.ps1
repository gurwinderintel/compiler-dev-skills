[CmdletBinding()]
param(
    [ValidateSet('codex', 'claude', 'both')]
    [string]$Target = 'both',

    [string]$Project,
    [string]$ProjectType = 'triton-xpu'
)

$ErrorActionPreference = 'Stop'
$Repo = $PSScriptRoot

function Copy-SkillGroup {
    param(
        [Parameter(Mandatory)] [string]$Source,
        [Parameter(Mandatory)] [string]$Destination,
        [Parameter(Mandatory)] [string]$Label
    )

    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        throw "Skill source '$Source' not found."
    }

    Write-Host "=== Installing $Label skills to $Destination ==="
    New-Item -ItemType Directory -Force -Path $Destination | Out-Null

    foreach ($SkillDir in Get-ChildItem -LiteralPath $Source -Directory) {
        $SkillDestination = Join-Path $Destination $SkillDir.Name
        New-Item -ItemType Directory -Force -Path $SkillDestination | Out-Null
        Copy-Item -Path (Join-Path $SkillDir.FullName '*') -Destination $SkillDestination -Recurse -Force
        Write-Host "  + $($SkillDir.Name)"
    }
}

function Install-ForAgent {
    param(
        [Parameter(Mandatory)] [ValidateSet('codex', 'claude')] [string]$Agent
    )

    switch ($Agent) {
        'codex' {
            $GlobalDestination = Join-Path $HOME '.codex\skills'
            $ProjectSkillSubdir = '.codex\skills'
        }
        'claude' {
            $GlobalDestination = Join-Path $HOME '.claude\skills'
            $ProjectSkillSubdir = '.claude\skills'
        }
    }

    Copy-SkillGroup -Source (Join-Path $Repo 'global') -Destination $GlobalDestination -Label "$Agent global"

    if ($Project) {
        $ProjectDestination = Join-Path $Project $ProjectSkillSubdir
        Copy-SkillGroup -Source $script:ProjectSkillsSource -Destination $ProjectDestination -Label "$Agent $ProjectType project"
    }
}

if ($Project) {
    if (-not (Test-Path -LiteralPath $Project -PathType Container)) {
        throw "Project path '$Project' not found."
    }

    $script:ProjectSkillsSource = Join-Path $Repo $ProjectType
    if (-not (Test-Path -LiteralPath $script:ProjectSkillsSource -PathType Container)) {
        $Available = Get-ChildItem -LiteralPath $Repo -Directory |
            Where-Object { $_.Name -notin @('.git', '.github', 'global', 'scripts') } |
            ForEach-Object { $_.Name }
        throw "Skills for '$ProjectType' not found. Available project types: $($Available -join ', ')"
    }
}

switch ($Target) {
    'codex' { Install-ForAgent -Agent codex }
    'claude' { Install-ForAgent -Agent claude }
    'both' {
        Install-ForAgent -Agent codex
        Install-ForAgent -Agent claude
    }
}

Write-Host 'Done.'