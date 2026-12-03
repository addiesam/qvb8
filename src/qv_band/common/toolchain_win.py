"""Windows build environment for the XPU (SYCL) kernels: MSVC + Intel oneAPI, found and loaded by the process itself.

XPU / Windows only. Nothing here is imported on Linux or on a CUDA machine: `jit_ext.load_sycl_ext` calls
`prepare()` just before a first-time build, and a machine that already has the built kernel in `.ext_cache`
never reaches it (so a deployment needs no compiler at all).

Why this exists: torch's extension builder wants `cl`, `link`, `icx` and `ocloc` on PATH plus the INCLUDE / LIB
variables their `vars.bat` scripts set. Asking the user to start every server from an "Intel oneAPI command
prompt" does not survive a double-clicked .bat, a service or an IDE terminal. So the two vendor scripts are run
once in a child `cmd`, and the environment they produce is copied into this process.

    QV_ONEAPI_ROOT   oneAPI install folder     (default: %ONEAPI_ROOT%, else "Program Files (x86)\\Intel\\oneAPI")
    QV_VCVARS        full path of vcvars64.bat (default: found with vswhere)
"""
from __future__ import annotations

import contextlib
import glob
import os
import shutil
import subprocess

_DONE = False


def _program_files() -> list[str]:
    return [p for p in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")) if p]


def find_vcvars() -> str | None:
    """vcvars64.bat of the newest Visual Studio / Build Tools that has the C++ x64 tools."""
    given = os.environ.get("QV_VCVARS")
    if given:
        return given if os.path.isfile(given) else None
    for pf in _program_files():
        vswhere = os.path.join(pf, "Microsoft Visual Studio", "Installer", "vswhere.exe")
        if os.path.isfile(vswhere):
            try:
                out = subprocess.run([vswhere, "-latest", "-products", "*", "-requires",
                                      "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                      "-property", "installationPath"],
                                     capture_output=True, text=True, timeout=60).stdout.strip()
            except (OSError, subprocess.SubprocessError):
                out = ""
            bat = os.path.join(out.splitlines()[0], "VC", "Auxiliary", "Build", "vcvars64.bat") if out else ""
            if os.path.isfile(bat):
                return bat
    for pf in _program_files():                      # no vswhere: look where the installers put it
        hits = sorted(glob.glob(os.path.join(pf, "Microsoft Visual Studio", "*", "*", "VC", "Auxiliary", "Build",
                                             "vcvars64.bat")), reverse=True)
        if hits:
            return hits[0]
    return None


def find_oneapi() -> str | None:
    """The oneAPI root that holds compiler\\latest\\env\\vars.bat."""
    cands = [os.environ.get("QV_ONEAPI_ROOT"), os.environ.get("ONEAPI_ROOT")]
    cands += [os.path.join(pf, "Intel", "oneAPI") for pf in _program_files()]
    for root in cands:
        if root and os.path.isfile(os.path.join(root, "compiler", "latest", "env", "vars.bat")):
            return root
    return None


def missing() -> list[str]:
    """What a first-time SYCL build still lacks, as sentences for an error message. Empty: ready to build."""
    need = []
    if not (shutil.which("cl") or find_vcvars()):
        need.append("MSVC C++ x64 build tools (Visual Studio 2022 Build Tools, 'Desktop development with C++')")
    if not (shutil.which("icx") or find_oneapi()):
        need.append("Intel oneAPI DPC++/C++ compiler (set QV_ONEAPI_ROOT if it is not in Program Files (x86)\\Intel\\oneAPI)")
    return need


def prepare() -> None:
    """Put cl / link / icx / ocloc and their INCLUDE / LIB on this process's environment. Idempotent."""
    global _DONE
    if _DONE or os.name != "nt":
        return
    lack = missing()
    if lack:
        raise RuntimeError("cannot build the XPU kernel on this machine, missing: " + "; ".join(lack))
    scripts = []
    if not shutil.which("cl"):
        scripts.append(find_vcvars())
    root = find_oneapi()
    if not shutil.which("icx"):
        scripts.append(os.path.join(root, "compiler", "latest", "env", "vars.bat"))
    if scripts:
        # `set` after the vendor scripts prints the environment they built; stderr is dropped because vcvars
        # complains about vswhere not being on PATH and then works anyway.
        line = " && ".join(f'call "{s}" >nul 2>&1' for s in scripts) + " && set"
        out = subprocess.run(f'cmd /d /s /c "{line}"', capture_output=True, timeout=300, shell=False).stdout
        for row in out.decode("mbcs", errors="replace").splitlines():
            key, sep, val = row.partition("=")
            if sep and key and not key.startswith("=") and os.environ.get(key) != val:
                os.environ[key] = val
    if root and not shutil.which("ocloc"):           # ahead-of-time device compile: torch links with -fsycl-targets=spir64_gen
        hits = sorted(glob.glob(os.path.join(root, "ocloc", "*", "bin", "ocloc.exe")), reverse=True)
        if hits:
            os.environ["PATH"] = os.path.dirname(hits[0]) + os.pathsep + os.environ.get("PATH", "")
    for tool in ("cl", "icx"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is still not on PATH after loading the compiler environment ({scripts})")
    _DONE = True


@contextlib.contextmanager
def oem_console():
    """Console output code page = the OEM page while compilers run.

    torch reads the `cl` banner and decodes it as OEM. A localized MSVC (only the 1028 resources installed here)
    prints that banner in the CONSOLE's code page, and a launcher that did `chcp 65001` makes it UTF-8: the decode
    then raises UnicodeDecodeError before anything is compiled. Restored on exit."""
    if os.name != "nt":
        yield
        return
    import ctypes
    k32 = ctypes.windll.kernel32
    old_out, old_in = k32.GetConsoleOutputCP(), k32.GetConsoleCP()
    oem = k32.GetOEMCP()
    changed = bool(old_out) and old_out != oem       # 0: no console attached -- nothing to switch
    if changed:
        k32.SetConsoleOutputCP(oem)
        k32.SetConsoleCP(oem)
    try:
        yield
    finally:
        if changed:
            k32.SetConsoleOutputCP(old_out)
            k32.SetConsoleCP(old_in)
