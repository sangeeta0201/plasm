; ============================================================================
; qwen4/kernels/k_qkvz_ba_b4.asm - CDNA4 (gfx950) B=4 GDN input projections in
; one dispatch: the qkvz Q4_0 GEMV (k_gemv_q4_0_b4_lx) and the ba Q8_0 GEMV
; (k_gemv_q8_b4_fast). Both read the same x and are independent.
;
; WGs [0, nB): k_gemv_q8_b4_fast, wave w of WG g = row 4 g + w (the WG id of
;   the 64-thread kernel), kernarg block at +0x40.
; WGs [nB, ..): k_gemv_q4_0_b4_lx, WG id - nB, kernarg block at +0x00.
; Both bodies are %included unchanged (-DBODY_ONLY), so the outputs are
; bit-identical to the two separate dispatches.
;
; Kernarg (112 B):
;   +0x00: k_gemv_q4_0_b4_lx kernarg (48 B)
;   +0x30: u32 nB = M_ba / 4
;   +0x40: k_gemv_q8_b4_fast kernarg (48 B)
; Launch: block_x = 256, grid_x = (nB + M_qkvz * K / 32768) * 256,
;   lds_bytes = 5 * K (k_gemv_q4_0_b4_lx; the ba rows use no LDS).
; Built by make FUSE=1.
; ============================================================================
bits 64
%include "cdna4_gfx950.inc"

CDNA4_KERNEL_DESC 256, 112, 20480, 176, 56, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORDX2    40, 0, 0x30                ; s40 = nB
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_GE_U32      2, 40
    C4_S_CBRANCH_SCC1    qkvz_entry
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 41, R_VSRC(1)            ; s41 = wave
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_S_NOP             4
    C4_S_LSHL_B32        2, 2, R_IMM(2)
    C4_S_ADD_U32         2, 2, 41                   ; s2 = row
    C4_S_ADD_U32         0, 0, R_IMM(64)
    C4_S_ADDC_U32        1, 1, R_IMM(0)             ; s[0:1] = ba kernarg block
    C4_S_BRANCH          ba_body
qkvz_entry:
    C4_S_SUB_U32         2, 2, 40

%define BODY_ONLY                                   ; the included kernels emit their code only
%include "k_gemv_q4_0_b4_lx.asm"

ba_body:
%include "k_gemv_q8_b4_fast.asm"
