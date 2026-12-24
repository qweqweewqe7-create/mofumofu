"""Package a Windows Release build. Only explicitly listed files enter the ZIPs."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
PROGRAMS = ("mofu.exe", "mofu-calibrate.exe")
RUNTIME = ("amdhip64_7.dll", "amd_comgr.dll", "rocm_kpack.dll")
CRT = ("msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll")
NOTICES = ("README.md", "README.ko.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "backends/gemma4/THIRD_PARTY_NOTICES.md",
           "backends/deepseek41/THIRD_PARTY_NOTICES.md", "backends/gemma4/LICENSE", "licenses/apache-2.0.txt")
STANDALONE_NOTICES = ("licenses/rocm_runtime.txt",)


def check_programs(folder, version):
    env = os.environ.copy()
    env.update(PATH=os.pathsep.join((str(Path(os.environ["SystemRoot"]) / "System32"), os.environ["SystemRoot"])),
               HIP_VISIBLE_DEVICES="-1")
    def run(name, arg):
        return subprocess.check_output([folder / name, arg], cwd=folder, env=env, timeout=30, stderr=subprocess.STDOUT)
    if run("mofu.exe", "--version").strip() != f"mofu {version}".encode():
        raise ValueError("Executable version differs from CMake")
    run("mofu-calibrate.exe", "--help")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="Directory of the HIP build with bundled ROCm DLLs")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("ROCM_PATH"), help="ROCm SDK root")
    parser.add_argument("--crt", type=Path, help="Directory of the redistributable Visual C++ DLLs, "
                        "default from VCToolsRedistDir of a Visual Studio prompt")
    parser.add_argument("--out", type=Path, help="New output directory, default out/mofu-VERSION")
    args = parser.parse_args()
    if not args.sdk:
        parser.error("set ROCM_PATH or pass --sdk")
    if not args.crt and (redist := os.environ.get("VCToolsRedistDir")):
        args.crt = next(Path(redist, "x64").glob("Microsoft.VC*.CRT"), None)
    if not args.crt:
        parser.error("run from a Visual Studio prompt or pass --crt")
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(mofu VERSION ([\d.]+) ", cmake)[1]
    version += re.search(r'set\(MOFU_VERSION_SUFFIX "([^"]*)"\)', cmake)[1]
    out = (args.out or ROOT / "out" / f"mofu-{version}").resolve()
    if out.exists():
        parser.error(f"{out} exists. Choose a new --out directory.")
    for name in RUNTIME:
        if digest(args.bin / name) != digest(args.sdk / "bin" / name):
            raise ValueError(f"{name} differs from the selected SDK")
    stb = (ROOT / "src/vision/third_party/stb_image.h").read_text(encoding="utf-8")
    license_text = stb[stb.rindex("ALTERNATIVE A - MIT License"):stb.rindex("ALTERNATIVE B")].rstrip("-\n")
    common = {name: ROOT / name for name in NOTICES}
    common.update({name: args.bin / name for name in PROGRAMS})
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        lines = []
        for kind in ("bin", "standalone"):
            path = stage / f"mofu-{version}-win64-rdna4-{kind}.zip"
            files = dict(common)
            if kind == "standalone":
                files.update({name: args.bin / name for name in RUNTIME})
                files.update({name: args.crt / name for name in CRT})
                files.update({name: ROOT / name for name in STANDALONE_NOTICES})
                files["licenses/amd_comgr.txt"] = args.sdk / "share/doc/amd_comgr/LICENSE.txt"
            with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as z:
                for name, source in files.items():
                    z.write(source, name)
                z.writestr("licenses/stb_image.txt", license_text + "\n")
            with ZipFile(path) as z:
                if z.testzip() or set(z.namelist()) != set(files) | {"licenses/stb_image.txt"}:
                    raise ValueError(f"Bad ZIP: {path}")
                if kind == "standalone":
                    clean = Path(tmp) / "mofu smoke"
                    z.extractall(clean)
                    check_programs(clean, version)
            lines.append(f"{digest(path)}  {path.name}\n")
        (stage / "SHA256SUMS.txt").write_bytes("".join(lines).encode("ascii"))
        stage.rename(out)
        print(out)
        print("".join(lines), end="")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


if __name__ == "__main__":
    main()
