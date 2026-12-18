#!/usr/bin/env python3
"""wt_stores.py - check that every store of gfx950 kernels built with -DWT_STORES is written through.

With -DWT_STORES, cdna4_gfx950.inc gives every global store sc0 sc1 (written through to memory at
system scope), and kfd_enqueue drops the release fence of each kernel dispatch (runtime/kfd.asm).
That is safe only if no kernel leaves a dirty L2 line that a later dispatch, possibly on another
XCD, could miss. This script disassembles each kernel with llvm-objdump and fails on any global,
buffer, flat or scalar store without sc0 sc1. RMW atomics need no check (they bypass L1 and are at
least agent scope); scratch stores are private to the lane.

usage: wt_stores.py [--objdump PATH] [--skip-desc N] BIN...
Exit status 0 = every store of every kernel is sc0 sc1.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amdgpu import wrap_amdgpu_elf

STORE = re.compile(r"^((global|buffer|flat)_store|s_(buffer_)?store)\w*")


def disassemble(path: Path, objdump: str, skip_desc: int) -> list[str]:
    """Instruction texts (mnemonic and operands) of a kernel .bin."""
    elf = wrap_amdgpu_elf(path.read_bytes()[skip_desc:], path.stem, "gfx950")
    with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as f:
        f.write(elf)
        tmp = Path(f.name)
    try:
        r = subprocess.run([objdump, "-d", "--mcpu=gfx950", str(tmp)], capture_output=True, text=True, check=False)
    finally:
        tmp.unlink(missing_ok=True)
    if r.returncode != 0:
        sys.exit(f"wt_stores: {objdump} failed on {path}:\n{r.stderr}")
    return [ln.split("//")[0].strip() for ln in r.stdout.splitlines() if ln.startswith("\t") and "//" in ln]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_files", type=Path, nargs="+")
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--skip-desc", type=int, default=256, help="bytes of HSA kernel descriptor to skip")
    args = ap.parse_args()
    if shutil.which(args.objdump) is None:
        sys.exit(f"wt_stores: {args.objdump} not found; pass --objdump (OBJDUMP=... for make verify)")
    n_st = bad = 0
    for path in args.bin_files:
        insns = disassemble(path, args.objdump, args.skip_desc)
        if not insns:
            sys.exit(f"wt_stores: no instructions in {path}")
        for ins in insns:
            if STORE.match(ins):
                n_st += 1
                if not {"sc0", "sc1"} <= set(ins.replace(",", " ").split()[1:]):
                    bad += 1
                    print(f"{path.name}: {ins}")
    if bad:
        sys.exit(f"wt_stores: FAIL, {bad} of {n_st} stores in {len(args.bin_files)} kernels lack sc0 sc1")
    print(f"wt_stores: PASS, all {n_st} stores in {len(args.bin_files)} kernels are sc0 sc1")


if __name__ == "__main__":
    main()
