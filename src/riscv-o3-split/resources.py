# Copyright (c) 2026 The Regents of The University of California
# SPDX-License-Identifier: BSD-3-Clause
"""Write gem5 resource catalogs for the two scalar split-access tests."""

import hashlib
import json
from pathlib import Path

BUILD = Path(__file__).resolve().parent / "build"
VERSION = "1.0.0"
PREFIX = "riscv-o3-split"
SOURCE = f"https://github.com/gem5/gem5-resources/tree/develop/src/{PREFIX}"
DIST = f"https://dist.gem5.org/dist/develop/test-progs/{PREFIX}/{VERSION}"


def resource(category, name, description, **fields):
    return {
        "id": name,
        "resource_version": VERSION,
        "category": category,
        "architecture": "RISCV",
        "author": ["Bobby R. Bruce"],
        "description": description,
        "license": "BSD-3-Clause",
        "tags": ["riscv", "baremetal", "mmu", "o3"],
        "source_url": SOURCE,
        "example_usage": (
            f'obtain_resource("{name}", resource_version="{VERSION}")'
        ),
        "gem5_versions": ["27.0"],
        **fields,
    }


def write_catalogs():
    binaries, workloads, members = [], [], []
    for case, purpose in (
        ("replay", "load replay on a conflict in the second page"),
        ("forward", "store forwarding across nonadjacent physical pages"),
    ):
        elf = BUILD / "elfs" / f"{case}.elf"
        name = f"{PREFIX}-{case}"
        binaries.append(
            resource(
                "binary",
                name,
                f"Self-checking RV64 ELF for O3 {purpose}.",
                url=f"{DIST}/{elf.name}",
                size=elf.stat().st_size,
                md5sum=hashlib.md5(elf.read_bytes()).hexdigest(),
                is_zipped=False,
                is_tar_archive=False,
            )
        )
        workload = f"{name}-run"
        workloads.append(
            resource(
                "workload",
                workload,
                f"Check O3 {purpose} on the RISC-V bare-metal test system.",
                function="set_bare_metal_workload",
                resources={
                    "binary": {"id": name, "resource_version": VERSION}
                },
                additional_params={
                    "riscv_profile": "RVA22S64",
                    "extra_extensions": ["Sv48"],
                    "allow_misaligned": True,
                },
            )
        )
        members.append(
            {
                "id": workload,
                "resource_version": VERSION,
                "input_group": [case],
            }
        )

    suite = resource(
        "suite",
        f"{PREFIX}-suite",
        "Scalar RV64 O3 tests for split accesses through Sv39 aliases.",
        workloads=members,
    )
    catalog = binaries + workloads + [suite]
    (BUILD / "resources.json").write_text(json.dumps(catalog, indent=4) + "\n")
    for binary in binaries:
        filename = Path(binary["url"]).name
        binary["url"] = (BUILD / "elfs" / filename).as_uri()
    (BUILD / "local.json").write_text(json.dumps(catalog, indent=4) + "\n")


if __name__ == "__main__":
    write_catalogs()
