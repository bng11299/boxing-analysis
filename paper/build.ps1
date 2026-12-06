<#
Builds the comps paper locally with MiKTeX, because the Overleaf free plan times out on it.

  powershell -ExecutionPolicy Bypass -File paper\build.ps1
  powershell -ExecutionPolicy Bypass -File paper\build.ps1 -Zip "$env:USERPROFILE\Downloads\PosePunch.zip"

-Zip takes the Overleaf "Download source" zip and copies its document.tex, references.bib and oxycomps.sty
over the files in paper\ first. Nothing else in the zip is used. The zip itself never goes into git
(paper\.gitignore blocks *.zip).

Runs pdflatex, biber, pdflatex, pdflatex, then prints the page count and every warning from the final pass.

Overleaf: the free plan's time limit has no room for biber, so the Overleaf project holds overleaf\latexmkrc
(it turns biber off) and a copy of the bibliography named output.bbl (Overleaf's job name is "output").
This script writes that copy to overleaf\output.bbl. After any change to a \cite or references.bib, upload
it to Overleaf again (File > Upload file, overwrite). The latexmkrc stays out of paper\ itself, because the
Makefile's latexmk would read it and skip biber too.
#>
param([string]$Zip)
$ErrorActionPreference = 'Stop'
$paper = $PSScriptRoot
$bin = Join-Path $env:LOCALAPPDATA 'Programs\MiKTeX\miktex\bin\x64'
if (-not (Test-Path (Join-Path $bin 'pdflatex.exe'))) {
    throw "MiKTeX not found in $bin. Install it: winget install --id MiKTeX.MiKTeX --exact --scope user"
}

if ($Zip) {
    $zipPath = (Resolve-Path $Zip).Path
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("overleaf-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory $tmp | Out-Null
    try {
        Expand-Archive -Path $zipPath -DestinationPath $tmp
        foreach ($f in @('document.tex', 'references.bib', 'oxycomps.sty')) {
            $src = Join-Path $tmp $f
            if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "$f is not in $zipPath" }
            Copy-Item -LiteralPath $src -Destination (Join-Path $paper $f) -Force
            "copied $f from the zip"
        }
    } finally { Remove-Item -Recurse -Force $tmp }
}

Push-Location $paper
try {
    $log = Join-Path $paper 'build.log'
    Remove-Item $log -ErrorAction SilentlyContinue
    $sw = [Diagnostics.Stopwatch]::StartNew()
    foreach ($step in @('pdflatex', 'biber', 'pdflatex', 'pdflatex')) {
        if ($step -eq 'biber') { $stepArgs = @('document') }
        else { $stepArgs = @('-interaction=nonstopmode', '-halt-on-error', 'document.tex') }
        # MiKTeX writes notices (such as "not checked for updates") to stderr; they are not failures.
        $ErrorActionPreference = 'Continue'
        & (Join-Path $bin "$step.exe") @stepArgs *>> $log
        $code = $LASTEXITCODE
        $ErrorActionPreference = 'Stop'
        "== $step exit $code" | Add-Content $log
        if ($code -ne 0) { throw "$step failed (exit $code); see $log" }
    }
    $pages = (Select-String -Path 'document.log' -Pattern 'Output written on document\.pdf \((\d+) pages').Matches[0].Groups[1].Value
    "built document.pdf: $pages pages in $([int]$sw.Elapsed.TotalSeconds) s"
    $warn = Select-String -Path 'document.log' -Pattern 'LaTeX Warning|Package \w+ Warning|Overfull|^!' | ForEach-Object { $_.Line }
    if ($warn) { "warnings in the final pass:"; $warn } else { "no warnings in the final pass" }
    Copy-Item -LiteralPath 'document.bbl' -Destination (Join-Path $paper 'overleaf\output.bbl') -Force
    "wrote overleaf\output.bbl (upload it to Overleaf after any citation change)"
} finally { Pop-Location }
