# Copyright (c) 2026 Bobby R. Bruce
# SPDX-License-Identifier: BSD-3-Clause

"""Build the selected ACT4 sources with Sail-backed expected results."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from resources import write_catalogs

ACT4_REVISION = "5cea4c08876c1844c827a878987c8d2f8b8cd305"
SOURCE_DIR = Path(__file__).resolve().parent


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def executable_path(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"executable not found: {name}")
    return str(Path(path).resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act4", required=True, type=Path)
    parser.add_argument("--act", default="act")
    parser.add_argument("--clang", default="clang")
    parser.add_argument("--objdump", default="llvm-objdump")
    parser.add_argument("--objcopy", default="llvm-objcopy")
    parser.add_argument("--sail", default="sail_riscv_sim")
    parser.add_argument("--output", type=Path, default=SOURCE_DIR / "build")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    act4 = args.act4.resolve()
    revision = run("git", "-C", str(act4), "rev-parse", "HEAD")
    if revision != ACT4_REVISION:
        parser.error(f"ACT4 must be at {ACT4_REVISION}; found {revision}")
    sail_version = run(args.sail, "--version")
    if "0.17.1" not in sail_version:
        parser.error(f"ACT4 expects Sail 0.17.1; found {sail_version}")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    act = executable_path(args.act)
    objcopy = executable_path(args.objcopy)

    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.mkdir(parents=True)

    config = output / "config"
    shutil.copytree(act4 / "config/gem5/gem5-rv64-max", config)
    config_file = config / "test_config.yaml"
    settings = {
        "compiler_exe": executable_path(args.clang),
        "objdump_exe": executable_path(args.objdump),
        "ref_model_exe": executable_path(args.sail),
    }
    config_text = config_file.read_text()
    for key, value in settings.items():
        config_text, count = re.subn(
            rf"^{key}:.*$",
            f"{key}: {value}",
            config_text,
            count=1,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise RuntimeError(f"missing ACT4 config key: {key}")
    config_file.write_text(config_text)

    test_dir = output / "tests"
    shutil.copytree(SOURCE_DIR / "tests", test_dir)
    shutil.copytree(act4 / "tests/env", test_dir / "env")
    selected = (SOURCE_DIR / "selected-tests.txt").read_text().splitlines()
    sources = [line for line in selected if line and not line.startswith("#")]
    actual_sources = sorted(
        str(path.relative_to(test_dir))
        for path in test_dir.glob("rv64i/*/*.S")
    )
    if sorted(sources) != actual_sources:
        raise RuntimeError("selected-tests.txt does not match the sources")

    workdir = output / "work"
    subprocess.run(
        [
            act,
            str(config_file),
            "--test-dir",
            str(test_dir),
            "--workdir",
            str(workdir),
            "--jobs",
            str(args.jobs),
        ],
        cwd=act4,
        check=True,
    )

    # Keep the license notices with every standalone ELF.
    notices = output / "licenses"
    notices.write_bytes(
        b"\n".join(
            (SOURCE_DIR / name).read_bytes()
            for name in ("NOTICE", "COPYING.APACHE", "COPYING.BSD")
        )
    )
    isa = json.loads((config / "gem5_isa.json").read_text())
    defaults = (isa["vlen"], isa["elen"], isa["privilege_mode_set"])
    if defaults != (256, 64, "MSU"):
        raise ValueError("The ACT4 ISA differs from the bare-metal defaults")
    manifest = []
    binaries = []
    (output / "bin").mkdir()
    for source in sources:
        relative = Path(source).with_suffix(".elf")
        elf = workdir / "gem5-rv64-max/elfs" / relative
        if not elf.is_file():
            raise RuntimeError(f"ACT4 did not produce {elf}")
        destination = output / "bin" / relative.name
        subprocess.run(
            [
                objcopy,
                "--strip-all",
                "--add-section",
                f".license={notices}",
                elf,
                destination,
            ],
            check=True,
        )
        binaries.append(destination)
        digest = hashlib.sha256(destination.read_bytes()).hexdigest()
        manifest.append(f"{digest}  {destination.name}")
    supplementary = []
    for source_name in ("masked-index-stride", "segmented-ff"):
        source = SOURCE_DIR / "regressions" / (source_name + ".S")
        elf = output / "bin" / ("riscv-rvv-" + source_name + ".elf")
        subprocess.run(
            [
                executable_path(args.clang),
                "--target=riscv64-unknown-elf",
                "-march=rv64gcv",
                "-fuse-ld=lld",
                "-nostdlib",
                f"-Wl,-T,{SOURCE_DIR / 'regressions/link.ld'}",
                "-I", str(SOURCE_DIR / "regressions"),
                str(source),
                "-o", str(elf),
            ],
            check=True,
        )
        supplementary.append(elf)
        digest = hashlib.sha256(elf.read_bytes()).hexdigest()
        manifest.append(f"{digest}  {elf.name}")
    write_catalogs(binaries, output, isa, supplementary)
    (output / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    print(
        f"Built {len(sources)} ACT4 and {len(supplementary)} "
        f"supplementary ELFs in {output / 'bin'}"
    )


if __name__ == "__main__":
    main()
