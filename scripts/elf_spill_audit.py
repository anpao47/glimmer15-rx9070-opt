#!/usr/bin/env python3
"""AMDHSA ELF register & spill audit for gfx1201 HIP kernels in libggml-hip.so."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys


def parse_kernels(notes_text: str) -> list[dict]:
    kernels: list[dict] = []
    in_kernels = False
    cur: dict | None = None
    for line in notes_text.splitlines():
        if line.strip() == "amdhsa.kernels:":
            in_kernels = True
            continue
        if not in_kernels:
            continue
        if line and not line[0].isspace() and not line.startswith("-"):
            # End of amdhsa.kernels block
            if cur is not None:
                kernels.append(cur)
                cur = None
            in_kernels = False
            continue
        if re.match(r"^\s*-\s*\.agpr_count:", line) or (re.match(r"^\s*-\s*\.", line)):
            if cur is not None:
                kernels.append(cur)
            cur = {}
            line_kv = re.sub(r"^\s*-\s*", "", line)
        else:
            line_kv = line.strip()
        if cur is None:
            continue
        m = re.match(r"^(\.[a-zA-Z0-9_]+):\s*(.+?)\s*$", line_kv)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        if k in (
            ".name",
            ".symbol",
            ".private_segment_fixed_size",
            ".group_segment_fixed_size",
            ".vgpr_count",
            ".sgpr_count",
            ".agpr_count",
            ".vgpr_spill_count",
            ".sgpr_spill_count",
            ".wavefront_size",
        ):
            try:
                cur[k[1:]] = int(v)
            except ValueError:
                cur[k[1:]] = v
    if cur is not None:
        kernels.append(cur)
    return kernels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", help="Path to libggml-hip.so or HIP ELF object")
    ap.add_argument("--readelf", required=True, help="Path to llvm-readelf")
    ap.add_argument(
        "--filter",
        default=r"(iq1_m|iq2_xxs|iq2_xs|iq2_s|iq3_xxs|iq3_s|q3_K|mmq_few.*iq3)",
        help="Case-insensitive regex to select modified kernels",
    )
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    ap.add_argument("--fail-on-spill", action="store_true")
    args = ap.parse_args()

    proc = subprocess.run(
        [args.readelf, "--notes", args.binary],
        capture_output=True,
        text=True,
        check=True,
    )
    kernels = parse_kernels(proc.stdout)
    if not kernels:
        print("ERROR: no amdhsa.kernels found in --notes output", file=sys.stderr)
        return 2

    pat = re.compile(args.filter, re.IGNORECASE)
    matched = [k for k in kernels if pat.search(str(k.get("name", "")))]
    matched_spills = [
        k for k in matched
        if k.get("private_segment_fixed_size", 0) > 0
        or k.get("vgpr_spill_count", 0) > 0
        or k.get("sgpr_spill_count", 0) > 0
    ]
    all_spills = [
        k for k in kernels
        if k.get("private_segment_fixed_size", 0) > 0
        or k.get("vgpr_spill_count", 0) > 0
        or k.get("sgpr_spill_count", 0) > 0
    ]

    summary = {
        "binary": args.binary,
        "total_kernels": len(kernels),
        "matched_kernels": len(matched),
        "matched_spills_count": len(matched_spills),
        "all_spills_count": len(all_spills),
        "filter": args.filter,
        "matched_spills": matched_spills,
        "other_spills": [
            {
                "name": k.get("name"),
                "priv": k.get("private_segment_fixed_size", 0),
                "vgpr_spill": k.get("vgpr_spill_count", 0),
                "sgpr_spill": k.get("sgpr_spill_count", 0),
                "vgpr": k.get("vgpr_count", 0),
            }
            for k in all_spills if k not in matched_spills
        ],
        "matched_stats": [
            {
                "name": k.get("name"),
                "priv": k.get("private_segment_fixed_size", 0),
                "vgpr": k.get("vgpr_count", 0),
                "sgpr": k.get("sgpr_count", 0),
                "vgpr_spill": k.get("vgpr_spill_count", 0),
                "sgpr_spill": k.get("sgpr_spill_count", 0),
                "lds": k.get("group_segment_fixed_size", 0),
            }
            for k in matched
        ],
    }

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(f"Total kernels: {len(kernels)}")
    print(f"Matched kernels ({args.filter}): {len(matched)}")
    print(f"Matched kernels with spill: {len(matched_spills)}")
    print(f"Unrelated (other) kernels with spill: {len(all_spills) - len(matched_spills)}")
    if matched_spills:
        print("\n=== MATCHED SPILLS (FAIL) ===")
        for k in matched_spills[:40]:
            print(
                f"  priv={k.get('private_segment_fixed_size', 0)}B "
                f"vgpr_spill={k.get('vgpr_spill_count', 0)} "
                f"sgpr_spill={k.get('sgpr_spill_count', 0)} "
                f"vgpr={k.get('vgpr_count', 0)} "
                f"{k.get('name')}"
            )
    if args.fail_on_spill and matched_spills:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
