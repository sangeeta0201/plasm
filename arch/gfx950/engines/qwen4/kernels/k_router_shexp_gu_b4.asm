; ============================================================================
; qwen4/kernels/k_router_shexp_gu_b4.asm - CDNA4 (gfx950) B=4 MoE router GEMV
; (BF16, M = 256 experts, K = 2048) and shared-expert gate/up/SwiGLU
; (k_shexp_gu_swiglu_b4) in one dispatch. Both read only the normed x.
;
; WGs [0, 64): router GEMV, wave w < 4 of WG g = row 4 g + w (waves 4..15
;   exit). The math of the k_gemv_bf16 .fast4 path (n_tok = 4): same loads,
;   same per-accumulator FMA order, same wave reduction, so the logits are
;   bit-identical. x of q-block 3 is loaded into q-block 0's registers once
;   those are consumed: 122 VGPRs, within the shexp body's budget.
; WGs [64, ..): k_shexp_gu_swiglu_b4 (incl. its run-ahead prefetch WGs),
;   WG id - 64, %included unchanged (-DBODY_ONLY).
;
; Kernarg (80 B):
;   +0x00: k_shexp_gu_swiglu_b4 kernarg (72 B incl. the prefetch table at +0x40)
;   +0x48: u64 address of the router kernarg (k_gemv_bf16 layout, 48 B:
;          y, W, x, M, K, y_stride, x_stride)
; Launch: block_x = 1024, grid_x = (64 + M_shexp / 32) * 1024, lds_bytes = 11264.
; Built by make FUSE=1.
; ============================================================================
bits 64
%include "cdna4_gfx950.inc"

; Lane l: W elements q*512 + 8l .. +7 in v[8 + 4q .. +3] (q = q-block 0..3),
; x of token t in v[RTR_X(q, t, 0) .. +7], accumulators v1, v2, v4, v5.
%define RTR_X(q, t, e) (24 + ((q) % 3) * 32 + (t) * 8 + (e))

%macro RTR_X_LOADS 1                            ; x of q-block %1, tokens 0..3
%assign %%t 0
%rep 4
%if %%t == 0
%assign %%SB 8
%else
%assign %%SB 16 + 2 * %%t
%endif
    C4_GLOBAL_LOAD_DWORDX4 RTR_X(%1, %%t, 0), (6 + (%1) / 2), %%SB, (((%1) & 1) * 2048), 0
    C4_GLOBAL_LOAD_DWORDX4 RTR_X(%1, %%t, 4), (6 + (%1) / 2), %%SB, (((%1) & 1) * 2048 + 16), 0
%assign %%t %%t + 1
%endrep
%endmacro

%macro RTR_FMA 1                                ; accumulate q-block %1
%assign %%i 0
%rep 4
    C4_V_LSHLREV_B32     120, R_IMM(16), (8 + (%1) * 4 + %%i)   ; w[2i]
    C4_V_AND_B32         121, 26, (8 + (%1) * 4 + %%i)          ; w[2i+1]
    C4_V_FMAC_F32        1, R_VSRC(120), RTR_X(%1, 0, 2 * %%i)
    C4_V_FMAC_F32        2, R_VSRC(120), RTR_X(%1, 1, 2 * %%i)
    C4_V_FMAC_F32        4, R_VSRC(120), RTR_X(%1, 2, 2 * %%i)
    C4_V_FMAC_F32        5, R_VSRC(120), RTR_X(%1, 3, 2 * %%i)
    C4_V_FMAC_F32        1, R_VSRC(121), RTR_X(%1, 0, 2 * %%i + 1)
    C4_V_FMAC_F32        2, R_VSRC(121), RTR_X(%1, 1, 2 * %%i + 1)
    C4_V_FMAC_F32        4, R_VSRC(121), RTR_X(%1, 2, 2 * %%i + 1)
    C4_V_FMAC_F32        5, R_VSRC(121), RTR_X(%1, 3, 2 * %%i + 1)
%assign %%i %%i + 1
%endrep
%endmacro

CDNA4_KERNEL_DESC 256, 80, 0, 122, 56, 0x80
times (256 - 64) db 0

    C4_S_MOV_B32_LIT     40, 64                     ; router WGs
    C4_S_CMP_GE_U32      2, 40
    C4_S_CBRANCH_SCC1    shexp_entry
    C4_S_LOAD_DWORDX2    42, 0, 0x48                ; s[42:43] = router kernarg block
    C4_V_LSHRREV_B32     1, R_IMM(6), 0
    C4_HAZ_READLANE
    C4_V_READFIRSTLANE_B32 41, R_VSRC(1)            ; s41 = wave
    C4_V_AND_B32         0, R_IMM(63), 0            ; v0 = lane
    C4_S_NOP             4
    C4_S_CMP_GE_U32      41, R_IMM(4)
    C4_S_CBRANCH_SCC1    router_end                 ; waves 4..15: no row
    C4_S_LSHL_B32        2, 2, R_IMM(2)
    C4_S_ADD_U32         2, 2, 41                   ; s2 = row
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LOAD_DWORDX8    4, 42, 0                   ; s[4:5]=y, s[6:7]=W, s[8:9]=x0, s10=M, s11=K
    C4_S_LOAD_DWORDX4    24, 42, 32                 ; s24=y_stride, s25=x_stride
    C4_S_WAITCNT_LGKMCNT 0
    C4_S_LSHL_B32        14, 2, R_IMM(12)           ; row * 4096 B (K = 2048 bf16)
    C4_S_ADD_U32         6, 6, 14
    C4_S_ADDC_U32        7, 7, R_IMM(0)
    C4_S_MOV_B32_LIT     26, 0xFFFF0000
    C4_S_MOV_B32_LIT     28, 4096
    C4_V_MOV_B32         1, R_IMM(0)
    C4_V_MOV_B32         2, R_IMM(0)
    C4_V_MOV_B32         4, R_IMM(0)
    C4_V_MOV_B32         5, R_IMM(0)
    C4_V_LSHLREV_B32     3, R_IMM(4), 0             ; lane * 16: W
    C4_V_LSHLREV_B32     6, R_IMM(5), 0             ; lane * 32: x of q-blocks 0, 1
    C4_V_ADD_U32         7, 28, 6                   ; + 4096: x of q-blocks 2, 3
    C4_S_ADD_U32         18, 8, 25
    C4_S_ADDC_U32        19, 9, R_IMM(0)
    C4_S_ADD_U32         20, 18, 25
    C4_S_ADDC_U32        21, 19, R_IMM(0)
    C4_S_ADD_U32         22, 20, 25
    C4_S_ADDC_U32        23, 21, R_IMM(0)           ; s[18:23] = x of tokens 1..3
    C4_GLOBAL_LOAD_DWORDX4 8, 3, 6, 0, 0
    C4_GLOBAL_LOAD_DWORDX4 12, 3, 6, 1024, 0
    C4_GLOBAL_LOAD_DWORDX4 16, 3, 6, 2048, 0
    C4_GLOBAL_LOAD_DWORDX4 20, 3, 6, 3072, 0
    RTR_X_LOADS          0
    RTR_X_LOADS          1
    RTR_X_LOADS          2
    C4_S_WAITCNT_VMCNT   16                         ; W, x of q-block 0
    RTR_FMA              0
    RTR_X_LOADS          3                          ; into q-block 0's registers
    C4_S_WAITCNT_VMCNT   16
    RTR_FMA              1
    C4_S_WAITCNT_VMCNT   8
    RTR_FMA              2
    C4_S_WAITCNT_VMCNT   0
    RTR_FMA              3
    C4_WAVE64_SUM_F32    1, 120
    C4_WAVE64_SUM_F32    2, 120
    C4_WAVE64_SUM_F32    4, 120
    C4_WAVE64_SUM_F32    5, 120
    C4_V_CMP_EQ_U32      R_IMM(0), 0                ; lane 0 stores the 4 sums
    C4_S_AND_SAVEEXEC_B64 34, S_VCC
    C4_S_LSHL_B32        17, 2, R_IMM(2)
    C4_S_ADD_U32         4, 4, 17
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_V_MOV_B32         6, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 1, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 2, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 4, 4, 0, 0
    C4_S_ADD_U32         4, 4, 24
    C4_S_ADDC_U32        5, 5, R_IMM(0)
    C4_GLOBAL_STORE_DWORD 6, 5, 4, 0, 0
router_end:
    C4_S_ENDPGM

shexp_entry:
    C4_S_SUB_U32         2, 2, 40

%define BODY_ONLY                                   ; the included kernel emits its code only
%include "k_shexp_gu_swiglu_b4.asm"
