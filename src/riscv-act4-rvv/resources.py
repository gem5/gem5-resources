# SPDX-License-Identifier: BSD-3-Clause
# Adapted from src/riscv-mmu/resources.py at
# f68a1b31616e3fdd2392aeb13795189f7cb73ce2.
"""Generate the versioned binary, workload and suite metadata for ACT4."""

import hashlib
import json

VERSION = "1.0.0"
PREFIX = "riscv-rvv-act"
SOURCE = (
    "https://github.com/gem5/gem5-resources/tree/develop/src/riscv-act4-rvv"
)
DIST = f"https://dist.gem5.org/dist/develop/test-progs/{PREFIX}/{VERSION}"


def resource(category, name, description, **fields):
    return {
        "category": category,
        "id": name,
        "resource_version": VERSION,
        "architecture": "RISCV",
        "description": description,
        "author": [
            "RISC-V International",
            "Harvey Mudd College",
            "Oklahoma State University",
            "UET Lahore",
            "Habib University",
        ],
        "license": "Apache-2.0 AND BSD-3-Clause",
        "source_url": SOURCE,
        "tags": ["riscv", "baremetal", "rvv", "act4"],
        "example_usage": (
            f'obtain_resource("{name}", resource_version="{VERSION}")'
        ),
        "gem5_versions": ["27.0"],
        **fields,
    }


def write_catalogs(elfs, output, isa):
    binaries = []
    workloads = []
    members = []
    local_urls = {}
    for elf in elfs:
        group = elf.stem
        name = PREFIX + "-" + group.lower().replace(".", "-")
        if name in local_urls:
            raise ValueError(f"Duplicate resource ID {name}")
        local_urls[name] = elf.as_uri()
        binaries.append(
            resource(
                "binary",
                name,
                f"Self-checking RV64 ACT4 bare-metal ELF for {group}.",
                url=f"{DIST}/{elf.name}",
                size=elf.stat().st_size,
                md5sum=hashlib.md5(elf.read_bytes()).hexdigest(),
                is_zipped=False,
                is_tar_archive=False,
            )
        )

        extension, instruction, _ = group.split("-")
        if instruction.startswith("vlseg"):
            family = "segmented-load"
        elif instruction.startswith("vsseg"):
            family = "segmented-store"
        elif instruction.startswith("vred"):
            family = "reduction"
        else:
            family = "arithmetic"
        groups = [extension.lower(), family]
        if instruction.endswith("ff.v"):
            groups.append("fault-only-first")
        workload = name + "-run"
        workloads.append(
            resource(
                "workload",
                workload,
                f"Run {group} on the gem5 RISC-V bare-metal test system.",
                function="set_bare_metal_workload",
                resources={
                    "binary": {"id": name, "resource_version": VERSION}
                },
                additional_params={
                    "riscv_profile": isa["riscv_profile"],
                    "extra_extensions": isa["extra_extensions"],
                },
            )
        )
        members.append(
            {
                "id": workload,
                "resource_version": VERSION,
                "input_group": groups,
            }
        )

    suite = resource(
        "suite",
        PREFIX + "-suite",
        "RV64 ACT4 vector tests for the gem5 bare-metal test system.",
        workloads=members,
    )
    records = binaries + workloads + [suite]
    (output / "resources.json").write_text(
        json.dumps(records, indent=4) + "\n"
    )
    for binary in binaries:
        binary["url"] = local_urls[binary["id"]]
    (output / "local.json").write_text(json.dumps(records, indent=4) + "\n")
