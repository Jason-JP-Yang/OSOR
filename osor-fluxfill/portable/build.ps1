# Build the portable OSOR runtime (osor.exe) against llama.cpp's prebuilt ggml DLLs.
#
# Inputs (see README.md, "Build"):
#   third_party\llama.cpp\ggml\include   ggml headers of the release tag (sparse git checkout)
#   third_party\llama-vulkan-bin\        the release's Windows Vulkan zip, extracted
# Output:
#   dist\osor-portable\                  osor.exe + the ggml / Vulkan / CPU-variant DLLs it loads
#
# Steps: MSVC environment (vcvars64) -> import libraries for ggml.dll / ggml-base.dll
# generated from their export tables (the release zip ships DLLs only) -> CMake + Ninja
# Release build -> copy the runtime files into dist\.
param(
    [string]$Config = "Release",
    [switch]$Clean
)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$tp = Join-Path $root "third_party"
$bin = Join-Path $tp "llama-vulkan-bin"
$inc = Join-Path $tp "llama.cpp\ggml\include"
$libdir = Join-Path $tp "importlibs"
$build = Join-Path $root "build"
$dist = Join-Path $root "dist\osor-portable"

foreach ($p in @($bin, $inc)) { if (-not (Test-Path $p)) { throw "missing $p (see README.md, Build)" } }

# --- MSVC environment ---------------------------------------------------------------------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio C++ build tools not found" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$env:PATH = (Split-Path $vswhere) + ";" + $env:PATH   # vcvars64.bat runs vswhere.exe itself
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}

# --- import libraries from the DLL export tables ------------------------------------------
New-Item -ItemType Directory -Force $libdir | Out-Null
foreach ($name in @("ggml", "ggml-base")) {
    $dll = Join-Path $bin "$name.dll"
    $def = Join-Path $libdir "$name.def"
    $lib = Join-Path $libdir "$name.lib"
    if ((Test-Path $lib) -and ((Get-Item $lib).LastWriteTime -gt (Get-Item $dll).LastWriteTime)) { continue }
    $exports = dumpbin /nologo /exports $dll | ForEach-Object {
        if ($_ -match "^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)") { $matches[1] }
    }
    @("LIBRARY $name.dll", "EXPORTS") + $exports | Set-Content -Encoding ascii $def
    lib /nologo /def:$def /machine:x64 /out:$lib | Out-Null
    Write-Host "import library $lib ($($exports.Count) exports)"
}

# --- configure + build --------------------------------------------------------------------
if ($Clean -and (Test-Path $build)) { Remove-Item -Recurse -Force $build }
cmake -S $root -B $build -G Ninja "-DCMAKE_BUILD_TYPE=$Config" "-DGGML_INCLUDE_DIR=$inc" "-DGGML_LIB_DIR=$libdir"
if ($LASTEXITCODE) { throw "cmake configure failed" }
cmake --build $build
if ($LASTEXITCODE) { throw "build failed" }

# --- assemble the portable folder ----------------------------------------------------------
New-Item -ItemType Directory -Force $dist | Out-Null
Copy-Item (Join-Path $build "osor.exe") $dist -Force
$runtime = @("ggml.dll", "ggml-base.dll", "ggml-vulkan.dll", "libomp.dll") +
           (Get-ChildItem $bin -Filter "ggml-cpu-*.dll" | ForEach-Object Name)
foreach ($f in $runtime) { Copy-Item (Join-Path $bin $f) $dist -Force }
Copy-Item (Join-Path $bin "LICENSE-LLVM-OpenMP") $dist -Force -ErrorAction SilentlyContinue
Write-Host "portable runtime in $dist"
