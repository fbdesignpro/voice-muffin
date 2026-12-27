# SPDX-FileCopyrightText: 2026 Francois Bertrand (fbdesignpro)
# SPDX-License-Identifier: GPL-3.0-or-later

[CmdletBinding()]
param(
    [string]$RepoUrl = "https://github.com/fbdesignpro/voice-muffin",
    [switch]$Unsigned,
    [switch]$SmallFixture,
    [string]$FixtureAssets
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
    throw "Repository Python was not found at $VenvPython"
}

$BuildArgs = @("--repo-root", $RepoRoot, "--repo-url", $RepoUrl)
if ($SmallFixture) { $BuildArgs += "--small-fixture" }
if ($Unsigned) { $BuildArgs += "--unsigned" }
if ($FixtureAssets) { $BuildArgs += @("--fixture-assets", $FixtureAssets) }
& $VenvPython -m voice_muffin.devtools.build_release @BuildArgs
exit $LASTEXITCODE
