; ============================================================================
; qwen4/kernels/k_router_dedup_shdn_b4.asm - CDNA4 (gfx950) B=4 MoE router
; select/dedup (k_router_select_dedup_b4) and shared-expert down GEMV
; (k_gemv_q4_0_b4, M = 2048, K = 512) in one dispatch. The two are
; independent: the down GEMV reads the shared-expert SwiGLU output.
;
; WGs [0, nR): k_router_select_dedup_b4 (nR = 1 + its run-ahead prefetch WGs),
;   kernarg block at +0x00.
; WGs [nR, ..): k_gemv_q4_0_b4, wave w of WG g = row 4 g + w (the WG id of
;   the 64-thread kernel), kernarg block at the address stored at +0x60.
; Both bodies are %included unchanged (-DBODY_ONLY), so the outputs are
; bit-identical to the two separate dispatches.
;
; Kernarg (112 B):
;   +0x00: k_router_select_dedup_b4 kernarg (96 B incl. the prefetch table
;          at +0x58), +0x34: u32 nR
;   +0x60: u64 address of the k_gemv_q4_0_b4 kernarg (48 B)
; Launch: block_x = 256, grid_x = (nR + M / 4) * 256, lds_bytes = 1280.
; Built by make FUSE=1.
; ============================================================================
bits 64
%include "cdna4_gfx950.inc"

CDNA4_KERNEL_DESC 256, 112, 1280, 132, 80, 0x80
times (256 - 64) db 0

    C4_S_LOAD_DWORD      40, 0, 0x34                ; s40 = nR
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_CMP_GE_U32      2, 40
    C4_S_CBRANCH_SCC0    router_body
    C4_S_LOAD_DWORDX2    42, 0, 0x60                ; s[42:43] = gemv kernarg block
    C4_S_SUB_U32         2, 2, 40
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 41, R_VSRC(1)            ; s41 = wave
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_S_NOP             4
    C4_S_LSHL_B32        2, 2, R_IMM(2)
    C4_S_ADD_U32         2, 2, 41                   ; s2 = row
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_MOV_B32         0, 42
    C4_S_MOV_B32         1, 43
    C4_S_BRANCH          shdn_body

%define BODY_ONLY                                   ; the included kernels emit their code only
router_body:
%include "k_router_select_dedup_b4.asm"

shdn_body:
%include "k_gemv_q4_0_b4.asm"
