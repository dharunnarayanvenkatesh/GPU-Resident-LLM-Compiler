/**
 * decode_setup.h
 * 
 * Host-side API for setting up and running GPU-resident LLM inference.
 * 
 * This is the user-facing API that:
 *   - Builds IR programs for specific model architectures
 *   - Manages GPU memory allocation for parameters and KV cache
 *   - Configures decode parameters (temperature, top-k, top-p)
 *   - Launches persistent decode kernels
 */

#ifndef DECODE_SETUP_H
#define DECODE_SETUP_H

#include "unified_types.h"
#include "ir_builder.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. MODEL ARCHITECTURE DESCRIPTORS
 * ======================================================================== */

typedef enum {
    MODEL_ARCH_LLAMA,
    MODEL_ARCH_LLAMA3,
    MODEL_ARCH_MISTRAL,
    MODEL_ARCH_MIXTRAL,
    MODEL_ARCH_GEMMA,
    MODEL_ARCH_QWEN,
    MODEL_ARCH_CUSTOM
} ModelArchitecture;

typedef struct {
    ModelArchitecture arch;
    uint32_t vocab_size;
    uint32_t hidden_dim;
    uint32_t intermediate_dim;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;      /* For GQA/MQA */
    uint32_t head_dim;
    uint32_t max_seq_length;
    uint32_t rope_theta;        /* RoPE base frequency */
    bool     use_gated_ffn;     /* SwiGLU vs standard GELU */
    bool     use_rmsnorm;       /* RMSNorm vs LayerNorm */
    float    rmsnorm_eps;
    DataType weight_dtype;      /* FP16, BF16, or FP32 */
    DataType compute_dtype;
} ModelConfig;

/* ========================================================================
 * 2. DECODE SESSION
 * ======================================================================== */

typedef struct {
    /* IR program (compiled or interpreted) */
    IRProgram*  ir_program;

    /* GPU memory handles */
    void*       gpu_embed_table;
    void*       gpu_lm_head;
    void*       gpu_norm_final;
    void**      gpu_layer_weights;  /* Array of layer weight pointers */
    void*       gpu_kv_cache_k;
    void*       gpu_kv_cache_v;
    void*       gpu_output_tokens;
    void*       gpu_output_length;

    /* Host staging buffers */
    uint32_t*   host_output_tokens;
    uint32_t*   host_output_length;

    /* Model dimensions (cached) */
    ModelConfig model;

    /* Decode parameters */
    float       temperature;
    uint32_t    top_k;
    float       top_p;
    uint32_t    max_new_tokens;
    uint32_t    eos_token_id;

    /* GPU handles */
    void*       hip_stream;
    int         gpu_device_id;

    /* Execution mode */
    bool        use_interpreter;    /* true = IR interpreter, false = specialized kernel */
    bool        use_flash_attention;

} DecodeSession;

/* ========================================================================
 * 3. SESSION LIFECYCLE
 * ======================================================================== */

/* Create a decode session for a model architecture */
DecodeSession* decode_session_create(const ModelConfig* config, int gpu_device);

/* Destroy session and free all resources */
void decode_session_destroy(DecodeSession* session);

/* ========================================================================
 * 4. WEIGHT LOADING
 * ======================================================================== */

/* Load model weights from host memory to GPU */
RocStatus decode_load_weights(DecodeSession* session,
                               const void* embed_table,
                               const void* lm_head,
                               const void* norm_final_weight);

/* Load layer weights */
RocStatus decode_load_layer_weights(DecodeSession* session,
                                     uint32_t layer_idx,
                                     const void* w_q, const void* w_k,
                                     const void* w_v, const void* w_o,
                                     const void* w_gate, const void* w_up,
                                     const void* w_down,
                                     const void* norm1_weight,
                                     const void* norm2_weight);

/* ========================================================================
 * 5. INFERENCE API
 * ======================================================================== */

/* Set decode parameters */
void decode_set_temperature(DecodeSession* session, float temp);
void decode_set_topk(DecodeSession* session, uint32_t k);
void decode_set_topp(DecodeSession* session, float p);
void decode_set_max_tokens(DecodeSession* session, uint32_t max_tokens);

/* Run inference: generate tokens from initial prompt */
RocStatus decode_generate(DecodeSession* session,
                           const uint32_t* prompt_tokens,
                           uint32_t prompt_length,
                           uint32_t* out_tokens,
                           uint32_t* out_length);

/* Run batch inference */
RocStatus decode_generate_batch(DecodeSession* session,
                                 const uint32_t** prompt_tokens,
                                 const uint32_t* prompt_lengths,
                                 uint32_t batch_size,
                                 uint32_t** out_tokens,
                                 uint32_t* out_lengths);

/* ========================================================================
 * 6. UTILITY
 * ======================================================================== */

/* Get pre-defined model configs */
const ModelConfig* decode_get_model_config(ModelArchitecture arch);

/* Print session info */
void decode_session_info(const DecodeSession* session, FILE* out);

#ifdef __cplusplus
}
#endif

#endif /* DECODE_SETUP_H */
