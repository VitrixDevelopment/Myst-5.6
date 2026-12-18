# PyInstaller spec: standalone and portable CPU desktop shells. Weights stay external.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).parent
static = root / "src" / "myst" / "server" / "static"
datas = [(str(static), "myst/server/static")]
datas += collect_data_files("myst", includes=["recipes/*.json"])
datas += collect_data_files("tokenizers")
datas += collect_data_files("safetensors")
binaries = collect_dynamic_libs("torch")
hidden = [
    "myst.cli", "myst.desktop", "myst.server.app", "uvicorn.logging", "uvicorn.loops",
    "uvicorn.loops.auto", "uvicorn.protocols", "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto", "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto", "uvicorn.lifespan", "uvicorn.lifespan.on",
    "webview", "webview.platforms.edgechromium", "clr_loader", "pythonnet",
]
a = Analysis(
    [str(root / "packaging" / "desktop_entry.py")],
    pathex=[str(root / "src")], binaries=binaries, datas=datas,
    hiddenimports=hidden, hookspath=[], runtime_hooks=[], excludes=[
        "tkinter", "matplotlib", "IPython", "jupyter", "pytest",
    ], noarchive=False,
)
pyz = PYZ(a.pure)
exe_options = {
    "console": False,
    "disable_windowed_traceback": False,
    "icon": str(root / "packaging" / "myst.ico"),
    "version": str(root / "packaging" / "myst_version.txt"),
}

# dist/Myst/Myst.exe plus _internal: portable folder; keep the folder together.
portable_exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Myst", **exe_options)
coll = COLLECT(portable_exe, a.binaries, a.datas, strip=False, upx=False, name="Myst")

# A distinct internal name keeps PKG archives separate. The verification script
# renames the final launcher to dist/Myst.exe after PyInstaller finishes.
standalone_exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [], name="Myst-standalone", **exe_options,
)
