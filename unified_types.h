/**
 * unified_types.h
 * 
 * Core type system for the GPU-Resident LLM Compiler.
 * Defines the Unified Intermediate Representation (IR) that is the backbone
 * of the entire compiler pipeline.
 * 
 * Target: AMD GPUs via ROCm/HIP
 * Architecture: Persistent kernel decode loop, no CPU roundtrips
 */

#ifndef UNIFIED_TYPES_H
#define UNIFIED_TYPES_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. NUMERIC TYPE SYSTEM
 * ======================================================================== */

typedef enum {
    DTYPE_FP32  = 0,
    DTYPE_FP16  = 1,
    DTYPE_BF16  = 2,
    DTYPE_INT32 = 3,
    DTYPE_INT8  = 4,
    DTYPE_BOOL  = 5,
    DTYPE_COUNT
} DataType;

static inline size_t dtype_size(DataType dt) {
    switch (dt) {
        case DTYPE_FP32:  return 4;
        case DTYPE_FP16:  return 2;
        case DTYPE_BF16:  return 2;
        case DTYPE_INT32: return 4;
        case DTYPE_INT8:  return 1;
        case DTYPE_BOOL:  return 1;
        default:          return 4;
    }
}

/* ========================================================================
 * 2. VALUE KINDS (SSA Values)
 * ======================================================================== */

typedef enum {
    VAL_CONST_FLOAT = 0,   /* Constant floating point */
    VAL_CONST_INT,         /* Constant integer */
    VAL_TENSOR,            /* Tensor reference */
    VAL_SCALAR,            /* Scalar register value */
    VAL_PREDICATE,         /* Boolean predicate for control flow */
    VAL_LABEL,             /* Branch target label */
    VAL_COUNT
} ValueKind;

/* SSA Value descriptor - everything is a value in our IR */
typedef struct {
    uint32_t    id;           /* Unique SSA ID */
    ValueKind   kind;         /* What kind of value */
    DataType    dtype;        /* Data type */
    union {
        float   f32_val;
        int32_t i32_val;
        uint32_t u32_val;
    } const_val;
    /* For tensors: shape info stored separately in tensor table */
    uint32_t    tensor_idx;   /* Index into tensor metadata table if VAL_TENSOR */
} Value;

/* ========================================================================
 * 3. TENSOR METADATA
 * ======================================================================== */

#define MAX_DIMS 4

typedef struct {
    uint32_t    id;           /* Tensor ID */
    char        name[64];     /* Debug name */
    DataType    dtype;
    uint32_t    ndims;
    uint32_t    dims[MAX_DIMS];
    uint32_t    strides[MAX_DIMS];
    uint64_t    gpu_addr;     /* Device memory address (set at runtime) */
    uint64_t    size_bytes;
    bool        is_param;     /* Model parameter (read-only during decode) */
    bool        is_kv_cache;  /* Part of KV cache */
    bool        is_output;    /* Output tensor */
} TensorMeta;

/* ========================================================================
 * 4. OPCODE DEFINITIONS
 * ======================================================================== */

/*
 * IR Opcodes are organized into categories:
 *   0x00-0x0F: Scalar arithmetic
 *   0x10-0x1F: Memory operations
 *   0x20-0x2F: Tensor operations
 *   0x30-0x3F: Decode-specific operations
 *   0x40-0x4F: Control flow
 *   0x50-0x5F: Wavefront/execution ops
 *   0x60-0x6F: Advanced tensor ops
 *   0xF0-0xFF: Special
 */

typedef enum {
    /* Scalar Arithmetic (0x00-0x0F) */
    OP_ADD          = 0x01,
    OP_SUB          = 0x02,
    OP_MUL          = 0x03,
    OP_DIV          = 0x04,
    OP_EXP          = 0x05,
    OP_LOG          = 0x06,
    OP_SQRT         = 0x07,
    OP_RSQRT        = 0x08,
    OP_MAX          = 0x09,
    OP_MIN          = 0x0A,
    OP_POW          = 0x0B,
    OP_NEG          = 0x0C,
    OP_ABS          = 0x0D,
    OP_CAST         = 0x0E,   /* Type conversion */

    /* Memory (0x10-0x1F) */
    OP_LOAD         = 0x10,   /* Load from tensor to register */
    OP_STORE        = 0x11,   /* Store register to tensor */
    OP_ALLOC        = 0x12,   /* Allocate device memory */
    OP_FREE         = 0x13,
    OP_MEMCPY       = 0x14,   /* Device-to-device copy */
    OP_MEMSET       = 0x15,

    /* Tensor Core Ops (0x20-0x2F) */
    OP_MATMUL       = 0x20,   /* General matrix multiply C = A*B + bias */
    OP_SOFTMAX      = 0x21,   /* Softmax over last dimension */
    OP_LAYERNORM    = 0x22,   /* Layer normalization */
    OP_RMSNORM      = 0x23,   /* RMSNorm (LLaMA-style) */
    OP_GELU         = 0x24,
    OP_SILU         = 0x25,
    OP_RELU         = 0x26,
    OP_TRANSPOSE    = 0x27,
    OP_RESHAPE      = 0x28,
    OP_CONCAT       = 0x29,
    OP_SPLIT        = 0x2A,
    OP_SUM_REDUCE   = 0x2B,   /* Reduction: sum over dimension */
    OP_MAX_REDUCE   = 0x2C,   /* Reduction: max over dimension */
    OP_BROADCAST    = 0x2D,

    /* Decode-Specific Ops (0x30-0x3F) */
    OP_SAMPLE_TOKEN     = 0x30,   /* Device-side token sampling */
    OP_EOS_CHECK        = 0x31,   /* Check if sampled token is EOS */
    OP_KV_CACHE_APPEND  = 0x32,   /* Append KV to cache */
    OP_KV_CACHE_READ    = 0x33,   /* Read KV from cache for attention */
    OP_UPDATE_POSITION  = 0x34,   /* Increment position counter */
    OP_GET_POSITION     = 0x35,   /* Get current position */
    OP_EMBED_LOOKUP     = 0x36,   /* Token embedding lookup */
    OP_LOGIT_TOPK       = 0x37,   /* Top-k filtering on logits */
    OP_LOGIT_TOPP       = 0x38,   /* Top-p (nucleus) filtering */
    OP_TEMPERATURE      = 0x39,   /* Apply temperature scaling */

    /* Control Flow (0x40-0x4F) */
    OP_LOOP_BEGIN       = 0x40,
    OP_LOOP_END         = 0x41,
    OP_IF_BEGIN         = 0x42,
    OP_IF_END           = 0x43,
    OP_BREAK            = 0x44,   /* Break out of decode loop */
    OP_CONTINUE         = 0x45,

    /* Wavefront/Execution (0x50-0x5F) */
    OP_WAVE_BARRIER     = 0x50,   /* __syncthreads() equivalent */
    OP_WAVE_REDUCE_SUM  = 0x51,   /* Wavefront-wide reduction */
    OP_WAVE_REDUCE_MAX  = 0x52,
    OP_WAVE_BROADCAST   = 0x53,   /* Broadcast from lane 0 */
    OP_WAVE_SHFL        = 0x54,   /* Shuffle within wavefront */
    OP_WAVE_MATCH       = 0x55,   /* Find matching values across wavefront */

    /* Advanced Tensor Ops (0x60-0x6F) */
    OP_FLASH_ATTN_FWD   = 0x60,   /* FlashAttention forward pass */
    OP_FLASH_ATTN_BWD   = 0x61,   /* FlashAttention backward (training) */
    OP_ROPE_APPLY       = 0x62,   /* Rotary position embedding */
    OP_GROUPED_MATMUL   = 0x63,   /* Grouped GEMM for MoE */

    /* Special (0xF0-0xFF) */
    OP_NOP              = 0xF0,
    OP_HALT             = 0xFF    /* Kernel termination */
} OpCode;

/* ========================================================================
 * 5. INSTRUCTION FORMAT
 * ======================================================================== */

#define MAX_OPERANDS 6

typedef struct {
    OpCode      opcode;
    uint32_t    result;         /* SSA result value ID */
    uint32_t    num_operands;
    uint32_t    operands[MAX_OPERANDS];  /* SSA operand IDs */

    /* Opcode-specific attributes */
    union {
        struct { uint32_t dim; } reduce_attr;           /* For reductions */
        struct { float temp; } sample_attr;             /* Temperature for sampling */
        struct { uint32_t k; } topk_attr;               /* Top-k value */
        struct { float p; } topp_attr;                  /* Top-p threshold */
        struct { uint32_t axis; } softmax_attr;         /* Softmax axis */
        struct { float eps; } norm_attr;                /* LayerNorm epsilon */
        struct { uint32_t max_iters; } loop_attr;       /* Max loop iterations */
        struct { uint32_t seq_len; uint32_t head_dim; } attn_attr;
    } attr;
} Instruction;

/* ========================================================================
 * 6. IR PROGRAM
 * ======================================================================== */

#define MAX_INSTRUCTIONS 65536
#define MAX_VALUES       65536
#define MAX_TENSORS      1024
#define MAX_KERNEL_ARGS  128

typedef struct {
    /* Program metadata */
    char        name[128];
    uint32_t    version;

    /* SSA value table */
    uint32_t    num_values;
    Value       values[MAX_VALUES];

    /* Tensor metadata table */
    uint32_t    num_tensors;
    TensorMeta  tensors[MAX_TENSORS];

    /* Instruction stream */
    uint32_t    num_instructions;
    Instruction instructions[MAX_INSTRUCTIONS];

    /* Kernel arguments (tensors passed from host) */
    uint32_t    num_kernel_args;
    uint32_t    kernel_arg_tensor_ids[MAX_KERNEL_ARGS];

    /* Decode-specific configuration */
    struct {
        uint32_t max_seq_length;
        uint32_t vocab_size;
        uint32_t hidden_dim;
        uint32_t num_heads;
        uint32_t num_layers;
        uint32_t head_dim;
        uint32_t batch_size;
        DataType compute_dtype;
        DataType param_dtype;
        bool     use_kv_cache;
        bool     use_flash_attention;
    } model_config;

    /* Execution hints for wavefront scheduling */
    struct {
        uint32_t wavefronts_per_block;
        uint32_t sequences_per_wavefront;
        uint32_t threads_per_wavefront;  /* 64 for AMD, 32 for CUDA */
    } exec_config;

} IRProgram;

/* ========================================================================
 * 7. EXECUTION CONTEXT (GPU-RESIDENT STATE)
 * ======================================================================== */

/* 
 * This structure lives entirely in GPU memory during decode.
 * No host pointers. No CPU roundtrips.
 */
typedef struct {
    /* Current decode state */
    uint32_t    current_position;       /* Current token position in sequence */
    uint32_t    current_token;          /* Last sampled token ID */
    uint32_t    sequence_length;        /* Actual sequence length so far */
    bool        eos_reached;            /* EOS token encountered */
    float       temperature;            /* Sampling temperature */
    uint32_t    top_k;                  /* Top-k sampling parameter */
    float       top_p;                  /* Top-p sampling parameter */

    /* RNG state for device-side sampling (xorshift) */
    uint32_t    rng_state[4];

    /* KV cache pointers - pre-allocated, GPU-resident */
    uint64_t    kv_cache_k_base;        /* Base address for K cache */
    uint64_t    kv_cache_v_base;        /* Base address for V cache */
    uint32_t    kv_cache_seq_stride;    /* Bytes per sequence in KV cache */
    uint32_t    kv_cache_layer_stride;  /* Bytes per layer in KV cache */

    /* Output token buffer (circular) */
    uint32_t    output_tokens[2048];    /* Generated token IDs */
    uint32_t    output_count;           /* Number of tokens generated */

    /* Attention mask / position info */
    float       attention_mask[2048];   /* Causal mask values */

    /* Wavefront execution state */
    uint32_t    wavefront_id;           /* Which wavefront this is */
    uint32_t    lane_id;                /* Lane within wavefront (0-63) */

} DecodeContext;

/* ========================================================================
 * 8. KERNEL LAUNCH DESCRIPTOR
 * ======================================================================== */

typedef struct {
    uint32_t    grid_dim_x;
    uint32_t    grid_dim_y;
    uint32_t    grid_dim_z;
    uint32_t    block_dim_x;    /* Should be 64 * wavefronts_per_block */
    uint32_t    block_dim_y;
    uint32_t    block_dim_z;
    uint32_t    shared_mem_bytes;
    void*       hip_stream;     /* hipStream_t handle */
} LaunchConfig;

/* ========================================================================
 * 9. ERROR CODES
 * ======================================================================== */

typedef enum {
    ROC_OK                  = 0,
    ROC_ERROR_INVALID_IR    = 1,
    ROC_ERROR_OUT_OF_MEMORY = 2,
    ROC_ERROR_KERNEL_FAIL   = 3,
    ROC_ERROR_INVALID_SHAPE = 4,
    ROC_ERROR_UNSUPPORTED   = 5,
    ROC_ERROR_RUNTIME       = 6
} RocStatus;

/* ========================================================================
 * 10. HELPER MACROS (for GPU and host)
 * ======================================================================== */

#ifdef __HIPCC__
    /* GPU-side macros */
    #define WAVE_SIZE 64
    #define LANE_ID (hipThreadIdx_x & 63)
    #define WAVE_ID (hipThreadIdx_x >> 6)
    #define __device_inline__ __device__ __forceinline__

    /* Wavefront intrinsics (AMD-specific) */
    #define WAVE_BARRIER() __syncthreads()
    #define WAVE_REDUCE_SUM(val) __reduce_add_sync(__activemask(), (val))
    #define WAVE_REDUCE_MAX(val) __reduce_max_sync(__activemask(), (val))
    #define WAVE_BROADCAST(val, src) __shfl(val, src)

#else
    /* Host-side macros */
    #define WAVE_SIZE 64
    #define __device_inline__
#endif

#ifdef __cplusplus
}
#endif

#endif /* UNIFIED_TYPES_H */
