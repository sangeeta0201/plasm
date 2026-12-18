#!/usr/bin/env python3
"""Byte identity of the fused dispatches of make FUSE=1 (main.asm Q4_FUSE) with
the dispatches they replace, on MI355X (gfx950).

  make -C arch/gfx950/engines/qwen4 FUSE=1                                # kernels in build/fuse/
  make -C arch/gfx950/tests/ktest                                         # the runner
  python3 arch/gfx950/tests/qwen4/ktest_fuse_b4.py build <dir> [build dir]  # <dir>/job.bin, meta.json
  arch/gfx950/tests/ktest/ktest_remote.sh <dir>                           # <dir>/out.bin
  python3 arch/gfx950/tests/qwen4/ktest_fuse_b4.py check <dir>            # exit 1 on any difference

Each case runs, on the same inputs, the kernels of the default build and then
the fused kernel, with the kernargs and launch geometry main.asm uses, and
compares every output byte, including GUARD bytes after each output:

  qkvz_ba    k_qkvz_ba_b4 = k_gemv_q4_0_b4_lx (QKVZ) + k_gemv_q8_b4_fast (BA)
  rtr_shexp  k_router_shexp_gu_b4 = k_gemv_bf16 (router logits) + k_shexp_gu_swiglu_b4
  rtr_shdn   k_router_dedup_shdn_b4 = k_router_select_dedup_b4 + k_gemv_q4_0_b4 (shared-expert down)
  gqa_q8     k_gqa_gate_fast_q8 = k_gqa_gate_fast + k_quant_q8_1 (attention output to Q8_1)

The router cases run without and with the run-ahead prefetch WGs
(pf_runahead.inc), with the WG counts of pf_host.inc. The kernels are taken from
the FUSE build directory, so they are assembled with -DWT_STORES as in the engine.
"""

import json
import sys
from pathlib import Path

import numpy as np

Q4 = Path(__file__).resolve().parents[2] / "engines" / "qwen4"
sys.path.insert(0, str(Q4.parents[1] / "tests" / "ktest"))
from ktest import Job, Kernarg

B = 4  # tokens of the verify pass (B_VERIFY)
N_EMBD, N_FF_SHEXP, N_EXPERT = 2048, 512, 256
M_QKVZ, M_BA = 12288, 64
MAX_SEQ = 2048  # KV cache positions (the FUSE build is MAX_SEQ = 2048)
GUARD = 256  # bytes after each output, compared too
FILL = 0xA5  # initial byte of every output
PF_SHEXP = (128, 1024)  # run-ahead WGs, block_x of host 5 (pf_host.inc pf_nwg, pf_block)
PF_RTR = (512, 256)  # host 6
SEED = 20261218

KERNELS = (
    "k_gemv_q4_0_b4_lx",
    "k_gemv_q8_b4_fast",
    "k_qkvz_ba_b4",
    "k_gemv_bf16",
    "k_shexp_gu_swiglu_b4",
    "k_router_shexp_gu_b4",
    "k_router_select_dedup_b4",
    "k_gemv_q4_0_b4",
    "k_router_dedup_shdn_b4",
    "k_gqa_gate_fast",
    "k_quant_q8_1",
    "k_gqa_gate_fast_q8",
)


def f16_scales(rng, n, lo, hi):
    return (rng.uniform(lo, hi, n) * rng.choice((-1.0, 1.0), n)).astype(np.float16)


def q4_0(rng, m, k):
    """Q4_0 [m][k]: per 32 values f16 d and 16 bytes of 4-bit values."""
    nb = m * k // 32
    blk = np.empty((nb, 18), np.uint8)
    blk[:, :2] = f16_scales(rng, nb, 1e-3, 2e-2).view(np.uint8).reshape(nb, 2)
    blk[:, 2:] = rng.integers(0, 256, (nb, 16), dtype=np.uint8)
    return blk


def q8_0(rng, m, k):
    """Q8_0 [m][k]: per 32 values f16 d and 32 int8."""
    nb = m * k // 32
    blk = np.empty((nb, 34), np.uint8)
    blk[:, :2] = f16_scales(rng, nb, 1e-3, 1e-2).view(np.uint8).reshape(nb, 2)
    blk[:, 2:] = rng.integers(-127, 128, (nb, 32), dtype=np.int8).view(np.uint8)
    return blk


def q8_1(rng, n_tok, k):
    """Q8_1 activations [n_tok][k]: per 32 values f32 d, f32 s = d * sum(q), 32 int8."""
    nb = n_tok * k // 32
    q = rng.integers(-127, 128, (nb, 32), dtype=np.int8)
    d = rng.uniform(5e-3, 5e-2, nb).astype(np.float32)
    s = (d * q.sum(1, dtype=np.int32)).astype(np.float32)
    blk = np.empty((nb, 40), np.uint8)
    blk[:, 0:4] = d.view(np.uint8).reshape(nb, 4)
    blk[:, 4:8] = s.view(np.uint8).reshape(nb, 4)
    blk[:, 8:] = q.view(np.uint8)
    return blk


def bf16(x):
    """float32 -> bfloat16 bits, round to nearest even."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def router_logits(rng):
    """B tokens x N_EXPERT: random, partly the same as token 0, integer ties, random."""
    lg = rng.standard_normal((B, N_EXPERT)).astype(np.float32)
    lg[1] = lg[0]
    lg[1, :5] = -9.0
    lg[2] = rng.integers(-3, 4, N_EXPERT).astype(np.float32)
    return lg


def gemv_ka(y, w, x, m, k, ys, xs):
    """Kernarg of the B = 4 GEMV kernels (k_gemv_q4_0_b4*, k_gemv_q8_b4_fast, k_gemv_bf16)."""
    return Kernarg().ptr(y).ptr(w).ptr(x).u32(m).u32(k).u32(ys).u32(xs).u32(B)


def pf_table(n_lanes, ranges):
    """Run-ahead prefetch list (pf_runahead.inc): count, n_lanes, then {base, n16}."""
    t = Kernarg().u32(len(ranges)).u32(n_lanes).u64(0)
    for base, nbytes in ranges:
        t.ptr(base).u32(nbytes // 16).u32(0)
    return t


class Build:
    def __init__(self, kdir):
        self.j = Job()
        self.rng = np.random.default_rng(SEED)
        self.code = {}
        for k in KERNELS:
            f = Path(kdir) / f"{k}.bin"
            if not f.exists():
                sys.exit(f"{f} missing: run make -C arch/gfx950/engines/qwen4 FUSE=1")
            self.code[k] = self.j.blob(f.read_bytes())
        self.cases = []

    def out(self, nbytes):
        return self.j.buf(np.full(nbytes + GUARD, FILL, np.uint8))

    def pair(self, outs, label, nbytes):
        """Two outputs of nbytes (default build, fused); returns their offsets."""
        r, f = self.out(nbytes), self.out(nbytes)
        outs.append((label, r, f, nbytes))
        return r, f

    def launch(self, k, ka, grid, block, lds):
        self.j.launch(self.code[k], ka, grid, block, lds)


def build_qkvz_ba(t, x_q8):
    """QKVZ (Q4_0 12288 x 2048, lx path) and BA (Q8_0 64 x 2048) GEMVs of the verify pass."""
    j, rng = t.j, t.rng
    wq, wb = j.buf(q4_0(rng, M_QKVZ, N_EMBD)), j.buf(q8_0(rng, M_BA, N_EMBD))
    outs = []
    yq_r, yq_f = t.pair(outs, "qkvz f32", B * M_QKVZ * 4)
    yb_r, yb_f = t.pair(outs, "ba f32", B * M_BA * 4)
    n_lx = M_QKVZ * N_EMBD // 32768

    def qkvz_ka(y):
        return gemv_ka(y, wq, x_q8, M_QKVZ, N_EMBD, M_QKVZ * 4, 2560)

    def ba_ka(y):
        return gemv_ka(y, wb, x_q8, M_BA, N_EMBD, M_BA * 4, 2560)

    t.launch("k_gemv_q4_0_b4_lx", qkvz_ka(yq_r), n_lx * 256, 256, 5 * N_EMBD)
    t.launch("k_gemv_q8_b4_fast", ba_ka(yb_r), M_BA * 64, 64, 32)
    ka = qkvz_ka(yq_f).at(0x30).u64(M_BA // 4).at(0x40).sub(ba_ka(yb_f))
    t.launch("k_qkvz_ba_b4", ka, (M_BA // 4 + n_lx) * 256, 256, 5 * N_EMBD)
    t.cases.append({"case": "qkvz_ba", "outputs": outs})
    return wq


def build_rtr_shexp(t, x_cur, x_cur_q8, pf_base, pf):
    """Router logits (BF16 256 x 2048, f32 x) next to the shared-expert gate/up/SwiGLU."""
    j, rng = t.j, t.rng
    wr = j.buf(bf16(rng.standard_normal((N_EXPERT, N_EMBD)) * 0.02))
    wg, wu = j.buf(q4_0(rng, N_FF_SHEXP, N_EMBD)), j.buf(q4_0(rng, N_FF_SHEXP, N_EMBD))
    outs = []
    lg_r, lg_f = t.pair(outs, "router logits f32", B * N_EXPERT * 4)
    sq_r, sq_f = t.pair(outs, "shexp Q8_1", B * N_FF_SHEXP // 32 * 40)
    n_pf, blk = PF_SHEXP if pf else (0, 1024)
    tab = pf_table(n_pf * blk, [(pf_base, 4 << 20)])

    def shexp_ka(out):
        ka = Kernarg().u64(0).ptr(wg).ptr(x_cur_q8).u32(N_FF_SHEXP).u32(N_EMBD).u32(2048).u32(2560)
        ka.ptr(wu).u64(0).ptr(out)
        return ka.ptr_rel(0xC0) if pf else ka.u64(0)

    def rtr_ka(y):
        return gemv_ka(y, wr, x_cur, N_EXPERT, N_EMBD, N_EXPERT * 4, N_EMBD * 4)

    n_sh = N_FF_SHEXP // 32
    ka = shexp_ka(sq_r)
    if pf:
        ka.at(0xC0).sub(tab)
    t.launch("k_shexp_gu_swiglu_b4", ka, (n_sh + n_pf) * 1024, 1024, 11264)
    t.launch("k_gemv_bf16", rtr_ka(lg_r), N_EXPERT * 64, 64, 0)
    ka = shexp_ka(sq_f).ptr_rel(0x80).at(0x80).sub(rtr_ka(lg_f))
    if pf:
        ka.at(0xC0).sub(tab)
    t.launch("k_router_shexp_gu_b4", ka, (64 + n_sh + n_pf) * 1024, 1024, 11264)
    t.cases.append({"case": "rtr_shexp" + ("_pf" if pf else ""), "outputs": outs})


def build_rtr_shdn(t, x_cur, pf_bases, pf):
    """Router top-8 + dedup (+ shared-expert gate) next to the shared-expert down GEMV (Q4_0 2048 x 512)."""
    j, rng = t.j, t.rng
    lg = j.buf(router_logits(rng))
    wsg = j.buf(rng.standard_normal(N_EMBD).astype(np.float32))
    wd, xd = j.buf(q4_0(rng, N_EMBD, N_FF_SHEXP)), j.buf(q8_1(rng, B, N_FF_SHEXP))
    outs = []
    ids = t.pair(outs, "top-8 ids", B * 8 * 4)
    wts = t.pair(outs, "top-8 weights", B * 8 * 4)
    uq = [t.pair(outs, f"dedup table {i}", 64 * 4) for i in range(3)]
    ysg = t.pair(outs, "shexp gate f32", B * 16)
    yd = t.pair(outs, "shexp down f32", B * N_EMBD * 4)
    n_pf, blk = PF_RTR if pf else (0, 256)
    tab = pf_table(n_pf * blk, [(b, 1 << 20) for b in pf_bases])

    def rtr_ka(s, nr=None):
        ka = Kernarg().ptr(ids[s]).ptr(wts[s]).ptr(lg).ptr(uq[0][s]).ptr(uq[1][s]).ptr(uq[2][s]).u32(B)
        if nr is not None:
            ka.u32(nr)
        ka.ptr(ysg[s]).ptr(wsg).ptr(x_cur).u32(16).u32(N_EMBD * 4)
        return ka.ptr_rel(0xC0) if pf else ka.u64(0)

    def shdn_ka(s):
        return gemv_ka(yd[s], wd, xd, N_EMBD, N_FF_SHEXP, N_EMBD * 4, N_FF_SHEXP // 32 * 40)

    ka = rtr_ka(0)
    if pf:
        ka.at(0xC0).sub(tab)
    t.launch("k_router_select_dedup_b4", ka, B * 64 + n_pf * blk, B * 64, 1280)
    t.launch("k_gemv_q4_0_b4", shdn_ka(0), N_EMBD * 64, 64, 0)
    ka = rtr_ka(1, nr=1 + n_pf * blk // 256).ptr_rel(0x80).at(0x80).sub(shdn_ka(1))
    if pf:
        ka.at(0xC0).sub(tab)
    t.launch("k_router_dedup_shdn_b4", ka, (B + N_EMBD) * 64 + n_pf * blk, 256, 1280)
    t.cases.append({"case": "rtr_shdn" + ("_pf" if pf else ""), "outputs": outs})


def build_gqa_q8(t, kc, vc, nb, seq):
    """Full-attention GQA + gate of nb tokens at positions seq .. seq + nb - 1, then Q8_1 of the output."""
    j, rng = t.j, t.rng
    q = j.buf(rng.standard_normal((nb, 16, 256)).astype(np.float32))
    g = j.buf(rng.standard_normal((nb, 16, 256)).astype(np.float32))
    outs = []
    o = t.pair(outs, "attention out f32", nb * 4096 * 4)
    q8 = t.pair(outs, "attention out Q8_1", nb * 4096 // 32 * 40)
    ws = [j.buf(0x8000 + nb * 2 * 32 * 8192) for _ in range(2)]  # zeroed work space and counters

    def gqa_ka(s):  # 0x3D800000 = f32 1/16, the attention scale
        return Kernarg().ptr(o[s]).ptr(q).ptr(kc).ptr(vc).ptr(g).u32(seq).u32(0x3D800000).ptr(ws[s])

    t.launch("k_gqa_gate_fast", gqa_ka(0), nb * 2 * 32 * 512, 512, 40960)
    t.launch("k_quant_q8_1", Kernarg().ptr(q8[0]).ptr(o[0]).u32(nb * 4096), nb * 4096, 64, 0)
    t.launch("k_gqa_gate_fast_q8", gqa_ka(1).ptr(q8[1]), nb * 2 * 32 * 512, 512, 40960)
    t.cases.append({"case": f"gqa_q8 B={nb} seq={seq}", "outputs": outs})


def build(job_dir, kdir):
    t = Build(kdir)
    rng = t.rng
    x_cur = t.j.buf(rng.standard_normal((B, N_EMBD)).astype(np.float32))
    x_cur_q8 = t.j.buf(q8_1(rng, B, N_EMBD))
    wq = build_qkvz_ba(t, x_cur_q8)
    for pf in (False, True):
        build_rtr_shexp(t, x_cur, x_cur_q8, wq, pf)
        build_rtr_shdn(t, x_cur, [wq, wq + (4 << 20), wq + (8 << 20)], pf)
    kc = t.j.buf(bf16(rng.standard_normal((MAX_SEQ, 2, 256))))
    vc = t.j.buf(bf16(rng.standard_normal((MAX_SEQ, 2, 256))))
    for nb, seq in ((1, 1), (1, 37), (4, 1001), (4, MAX_SEQ - 4)):
        build_gqa_q8(t, kc, vc, nb, seq)
    job_dir = Path(job_dir)
    t.j.write(job_dir / "job.bin")
    (job_dir / "meta.json").write_text(json.dumps({"guard": GUARD, "fill": FILL, "cases": t.cases}, indent=1))
    print(f"{job_dir}/job.bin: {len(t.cases)} cases, {len(t.j.launches)} launches, kernels from {kdir}")


def check(job_dir):
    job_dir = Path(job_dir)
    if not (job_dir / "out.bin").exists():
        sys.exit(f"{job_dir}/out.bin missing: run arch/gfx950/tests/ktest/ktest_remote.sh {job_dir}")
    meta = json.loads((job_dir / "meta.json").read_text())
    out = Job.read(job_dir / "out.bin")
    guard, fill, n_fail = meta["guard"], meta["fill"], 0
    for c in meta["cases"]:
        bad = []
        for label, r, f, n in c["outputs"]:
            a = Job.view(out, r, np.uint8, n + guard)
            b = Job.view(out, f, np.uint8, n + guard)
            diff = np.flatnonzero(a != b)
            if diff.size:
                bad.append(f"{label}: {diff.size} bytes differ, first at byte {diff[0]}")
            elif np.all(a[:n] == fill):
                bad.append(f"{label}: not written")
            elif np.any(a[n:] != fill):
                bad.append(f"{label}: written past its end")
        sizes = ", ".join(f"{label} {n} B" for label, _, _, n in c["outputs"])
        print(("FAIL " if bad else "PASS ") + c["case"] + (": " + "; ".join(bad) if bad else f" ({sizes})"))
        n_fail += bool(bad)
    print(f"{len(meta['cases']) - n_fail} of {len(meta['cases'])} cases byte-identical")
    return n_fail == 0


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("build", "check"):
        sys.exit(__doc__)
    if sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else Q4 / "build" / "fuse")
    else:
        sys.exit(0 if check(sys.argv[2]) else 1)
