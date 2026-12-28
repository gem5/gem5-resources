# SPDX-License-Identifier: BSD-3-Clause
"""Build the scalar MMU suite from a pinned ACT4 checkout."""

import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML

from resources import write_catalogs

ROOT = Path(__file__).resolve().parent
REVISION = "5cea4c08876c1844c827a878987c8d2f8b8cd305"
BASE = Path("config/gem5/gem5-RVA23S64")
ROCKET = Path("config/cores/rocket/rocket-saturn-rv64gcvh")


def configure(name, dest):
    """Adapt ACT's gem5 reference profile without changing the tests."""
    yaml = YAML(typ="safe", pure=True)
    hypervisor = name == "mhsu"
    shutil.copytree(BASE, dest)
    cfg = yaml.load(BASE / "test_config.yaml")
    cfg.update(name=name, compiler_exe="clang", objdump_exe="llvm-objdump")
    yaml.dump(cfg, dest / "test_config.yaml")
    udb = yaml.load(BASE / cfg["udb_config"])
    sail = json.loads((BASE / "sail.json").read_text())
    for ext in udb["implemented_extensions"]:
        if ext["name"] in ("Sm", "S"):
            ext["version"] = "= 1.13.0"
    sail["base"]["privileged_isa_version"] = "Privileged_ISA_1_13"
    params = udb["params"]
    params["CONFIG_PTR_ADDRESS"] = 0
    udb["implemented_extensions"] = [
        e
        for e in udb["implemented_extensions"]
        if not e["name"].startswith(("V", "Zv"))
    ]
    sail["extensions"]["V"]["support_level"] = "Disabled"
    for k, v in sail["extensions"].items():
        if k.startswith("Zv"):
            v["supported"] = False
    for key in list(params):
        if key.startswith(
            ("VECTOR_", "VFREDUSUM_", "RESERVED_VSET", "RVV_")
        ) or key in (
            "ELEN",
            "VLEN",
            "FOLLOW_VTYPE_RESET_RECOMMENDATION",
            "IMPRECISE_VECTOR_TRAP_SETTABLE",
            "HW_MSTATUS_VS_DIRTY_UPDATE",
            "LEGAL_VSTART",
            "MUTABLE_MISA_V",
            "SEW_MIN",
            "VSSTATUS_VS_EXISTS",
            "SUPPORT_FRACTIONAL_LMUL_BEYOND_REQUIRED",
            "VILL_SET_ON_RESERVED_VTYPE",
        ):
            del params[key]
    params["MSTATUS_VS_LEGAL_VALUES"] = [0]
    extensions = ["Svade", "Svadu", "Sv48"]
    if name != "no-napot":
        extensions.append("Svnapot")
    if name == "msu":
        extensions.append("Sv57")
    if hypervisor:
        extensions.append("H")
        # Reuse ACT's RV64 H parameter block with no guest interrupt files.
        h = yaml.load(ROCKET / (ROCKET.name + ".yaml"))["params"]
        params["MUTABLE_MISA_H"] = False
        keys = list(h)
        for k in keys[keys.index("VSXLEN") :]:
            params[k] = h[k]
        params["VMID_WIDTH"] = 14
        for bit in (2, 6, 10):
            params["MIDELEG_DELEGATABLE"][bit] = True
        for bit in (10, 20, 21, 22, 23):
            params["MEDELEG_DELEGATABLE"][bit] = True
        sail["base"]["medeleg"]["delegatable_bits"]["value"] = "0x00f0b7ff"
        hv = sail["extensions"]["H"]
        hv["geilen"] = 0
        hv["vsatp_modes"]["Sv57"] = hv["hgatp_modes"]["Sv57x4"] = False
        for kind in hv["transformed_instruction"]:
            hv["transformed_instruction"][kind] = False
    for ext in extensions:
        udb["implemented_extensions"].append(dict(name=ext, version="= 1.0.0"))
        sail["extensions"][ext]["supported"] = True
    yaml.dump(udb, dest / cfg["udb_config"])
    (dest / "sail.json").write_text(json.dumps(sail))


def profile(source):
    if "_H" in source.name:
        return "mhsu"
    if "svnapot_not_supported" in source.name:
        return "no-napot"
    return "msu"


def build(work, output):
    # Distribute the notices with each standalone ELF. The extra section
    # is not allocated in the simulated address space.
    license_file = work / "licenses"
    license_file.write_bytes(
        b"\n".join(
            (ROOT / name).read_bytes()
            for name in ("NOTICE", "COPYING.APACHE", "COPYING.BSD")
        )
    )
    for name in ("msu", "mhsu", "no-napot"):
        dest = work / name
        configure(name, dest)
        tests = dest / "tests"
        shutil.copytree("tests/env", tests / "env")
        sources = []
        for source in sorted((ROOT / "tests").glob("priv/*/*.S")):
            if profile(source) != name:
                continue
            rel = source.relative_to(ROOT / "tests")
            if source.read_bytes() != (Path("tests") / rel).read_bytes():
                raise ValueError(f"{rel} differs from ACT {REVISION}")
            (tests / rel.parent).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, tests / rel)
            sources.append(rel)

        subprocess.run(
            [
                "act",
                dest / "test_config.yaml",
                "-t",
                tests,
                "-w",
                work / "work",
                "-j",
                "4",
            ],
            check=True,
        )
        for rel in sources:
            elf = work / "work" / name / "elfs" / rel.with_suffix(".elf")
            subprocess.run(
                [
                    "llvm-objcopy",
                    "--strip-debug",
                    "--add-section",
                    f".license={license_file}",
                    elf,
                    output / elf.name,
                ],
                check=True,
            )


if __name__ == "__main__":
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        != REVISION
    ):
        raise SystemExit(f"Run in a riscv-arch-test checkout at {REVISION}")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        output = work / "output"
        output.mkdir()
        build(work, output)
        # Catalog only this build's results, even after a test is removed.
        binaries = ROOT / "build/elfs"
        binaries.mkdir(parents=True, exist_ok=True)
        paths = [
            shutil.copyfile(elf, binaries / elf.name)
            for elf in sorted(output.glob("*.elf"))
        ]
        write_catalogs(paths, ROOT / "build")
