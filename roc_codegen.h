/**
 * roc_codegen.h
 * 
 * AMDGPU LLVM Code Generation Backend.
 * 
 * This module provides a path from Unified IR directly to AMDGPU machine code
 * via LLVM's AMDGPU backend. This enables:
 *   - Ahead-of-time (AOT) compilation for specific GPU architectures
 *   - Aggressive optimization passes (instruction scheduling, register allocation)
 *   - Direct MFMA instruction generation for matrix operations
 *   - Custom kernel fusion across decode loop iterations
 * 
 * Status: Foundation for future extension. Current interpreter path is primary.
 */

#ifndef ROC_CODEGEN_H
#define ROC_CODEGEN_H

#include "unified_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. CODEGEN CONFIGURATION
 * ======================================================================== */

typedef enum {
    AMDGPU_GFX900,   /* Vega */
    AMDGPU_GFX906,   /* Vega 20 */
    AMDGPU_GFX908,   /* MI100 (CDNA1) */
    AMDGPU_GFX90A,   /* MI200 (CDNA2) */
    AMDGPU_GFX942,   /* MI300 (CDNA3) */
    AMDGPU_GFX1030,  /* RDNA2 */
    AMDGPU_GFX1100,  /* RDNA3 */
    AMDGPU_ARCH_COUNT
} AMDGPUArch;

typedef struct {
    AMDGPUArch  target_arch;
    bool        enable_mfma;        /* Use matrix-fused multiply-add */
    bool        enable_fp16;        /* FP16/BF16 fast paths */
    bool        enable_async_copy;  /* Global->LDS async copies */
    bool        enable_sram_ecc;    /* SRAM ECC (MI300) */
    uint32_t    lds_size;           /* LDS allocation per workgroup */
    uint32_t    num_sgprs;          /* Scalar GPR budget */
    uint32_t    num_vgprs;          /* Vector GPR budget */
    bool        dump_ir;            /* Dump LLVM IR for debugging */
    bool        dump_asm;           /* Dump GCN assembly */
} CodeGenConfig;

/* ========================================================================
 * 2. COMPILED KERNEL HANDLE
 * ======================================================================== */

typedef struct {
    void*       hip_module;         /* hipModule_t */
    void*       hip_function;       /* hipFunction_t */
    char*       kernel_name;
    size_t      code_size;
    void*       code_object;        /* ELF code object buffer */
    AMDGPUArch  compiled_arch;
} CompiledKernel;

/* ========================================================================
 * 3. CODEGEN API
 * ======================================================================== */

/* Initialize LLVM AMDGPU backend */
RocStatus roc_codegen_init(void);
void      roc_codegen_shutdown(void);

/* Compile IR program to AMDGPU machine code */
RocStatus roc_codegen_compile(const IRProgram* program,
                               const CodeGenConfig* config,
                               CompiledKernel** out_kernel);

/* Free compiled kernel resources */
void roc_codegen_free_kernel(CompiledKernel* kernel);

/* Get kernel launch configuration optimized for the compiled kernel */
RocStatus roc_codegen_get_launch_config(const CompiledKernel* kernel,
                                         LaunchConfig* out_config);

/* Dump compiled code object to file (for inspection) */
RocStatus roc_codegen_dump_code_object(const CompiledKernel* kernel,
                                        const char* filename);

/* Query supported features for target architecture */
RocStatus roc_codegen_query_features(AMDGPUArch arch, 
                                      char* feature_string,
                                      size_t max_len);

#ifdef __cplusplus
}
#endif

#endif /* ROC_CODEGEN_H */
