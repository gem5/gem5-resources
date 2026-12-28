# SPDX-License-Identifier: BSD-3-Clause
"""Generate the versioned binary, workload and suite metadata for ACT4."""

import hashlib
import json

VERSION = "1.0.0"
PREFIX = "riscv-mmu-act"
SOURCE = "https://github.com/gem5/gem5-resources/tree/develop/src/riscv-mmu"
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
        "tags": ["riscv", "baremetal", "mmu", "act4"],
        "example_usage": f'obtain_resource("{name}", resource_version="{VERSION}")',
        "gem5_versions": ["27.0"],
        **fields,
    }


def write_catalogs(elfs, output):
    binaries = []
    workloads = []
    members = []
    local_urls = {}
    for elf in elfs:
        group = elf.stem.removesuffix("-00")
        name = PREFIX + "-" + group.lower().replace("_", "-")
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

        mode = next(
            part
            for part in group.split("_")
            if part.startswith("sv") and part[2].isdigit()
        )
        groups = [group.split("_")[0].lower(), mode]
        extensions = ["Sv57" if mode == "sv57" else "Sv48"]
        if "svnapot_not_supported" not in group:
            extensions.append("Svnapot")
        if group.startswith("Svadu_"):
            extensions.append("Svadu")
        if "_H" in group:
            extensions.append("H")
            groups.append("hypervisor")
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
                    "riscv_profile": "RVA22S64",
                    "extra_extensions": extensions,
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
        "Scalar RV64 ACT4 page-table tests for the gem5 bare-metal test system.",
        workloads=members,
    )
    records = binaries + workloads + [suite]
    (output / "resources.json").write_text(
        json.dumps(records, indent=4) + "\n"
    )
    for binary in binaries:
        binary["url"] = local_urls[binary["id"]]
    (output / "local.json").write_text(json.dumps(records, indent=4) + "\n")
