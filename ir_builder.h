/**
 * ir_builder.h
 * 
 * IR Construction API for the GPU-Resident LLM Compiler.
 * Provides a builder-pattern interface to construct IR programs
 * that compile to persistent GPU kernels.
 */

#ifndef IR_BUILDER_H
#define IR_BUILDER_H

#include "unified_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. IR BUILDER STATE
 * ======================================================================== */

typedef struct {
    IRProgram*  program;
    uint32_t    next_value_id;
    uint32_t    next_tensor_id;
    uint32_t    loop_depth;
    uint32_t    current_block;      /* Basic block ID for control flow */
    bool        finalized;
} IRBuilder;

/* ========================================================================
 * 2. BUILDER LIFECYCLE
 * ======================================================================== */

IRBuilder*  ir_builder_create(const char* name);
void        ir_builder_destroy(IRBuilder* builder);
IRProgram*  ir_builder_finalize(IRBuilder* builder);
void        ir_program_dump(const IRProgram* prog, FILE* out);

/* ========================================================================
 * 3. VALUE CREATION
 * ======================================================================== */

/* Constants */
uint32_t ir_const_f32(IRBuilder* b, float val);
uint32_t ir_const_i32(IRBuilder* b, int32_t val);

/* Tensor declaration (returns tensor ID, creates VAL_TENSOR value) */
uint32_t ir_tensor_declare(IRBuilder* b, const char* name, DataType dtype,
                           uint32_t ndims, const uint32_t* dims,
                           bool is_param, bool is_kv_cache);

/* ========================================================================
 * 4. SCALAR OPERATIONS
 * ======================================================================== */

uint32_t ir_add(IRBuilder* b, uint32_t a, uint32_t b_val);
uint32_t ir_sub(IRBuilder* b, uint32_t a, uint32_t b_val);
uint32_t ir_mul(IRBuilder* b, uint32_t a, uint32_t b_val);
uint32_t ir_div(IRBuilder* b, uint32_t a, uint32_t b_val);
uint32_t ir_exp(IRBuilder* b, uint32_t a);
uint32_t ir_sqrt(IRBuilder* b, uint32_t a);
uint32_t ir_rsqrt(IRBuilder* b, uint32_t a);
uint32_t ir_max(IRBuilder* b, uint32_t a, uint32_t b_val);
uint32_t ir_min(IRBuilder* b, uint32_t a, uint32_t b_val);
uint32_t ir_cast(IRBuilder* b, uint32_t a, DataType to_dtype);

/* ========================================================================
 * 5. MEMORY OPERATIONS
 * ======================================================================== */

uint32_t ir_load(IRBuilder* b, uint32_t tensor_val, uint32_t* indices, uint32_t nidx);
void     ir_store(IRBuilder* b, uint32_t tensor_val, uint32_t* indices, 
                  uint32_t nidx, uint32_t value);

/* ========================================================================
 * 6. TENSOR OPERATIONS
 * ======================================================================== */

uint32_t ir_matmul(IRBuilder* b, uint32_t a, uint32_t b, uint32_t bias);
uint32_t ir_softmax(IRBuilder* b, uint32_t input, uint32_t axis);
uint32_t ir_layernorm(IRBuilder* b, uint32_t input, uint32_t gamma, 
                      uint32_t beta, float eps);
uint32_t ir_rmsnorm(IRBuilder* b, uint32_t input, uint32_t weight, float eps);
uint32_t ir_gelu(IRBuilder* b, uint32_t input);
uint32_t ir_silu(IRBuilder* b, uint32_t input);
uint32_t ir_sum_reduce(IRBuilder* b, uint32_t input, uint32_t dim);
uint32_t ir_max_reduce(IRBuilder* b, uint32_t input, uint32_t dim);

/* ========================================================================
 * 7. DECODE-SPECIFIC OPERATIONS
 * ======================================================================== */

uint32_t ir_sample_token(IRBuilder* b, uint32_t logits, float temperature,
                         uint32_t top_k, float top_p);
uint32_t ir_eos_check(IRBuilder* b, uint32_t token_id, uint32_t eos_token_id);
void     ir_kv_cache_append(IRBuilder* b, uint32_t k_tensor, uint32_t v_tensor,
                            uint32_t layer_idx, uint32_t position);
uint32_t ir_kv_cache_read(IRBuilder* b, uint32_t layer_idx, uint32_t head_idx,
                          uint32_t position, bool is_key);
void     ir_update_position(IRBuilder* b, uint32_t pos_val);
uint32_t ir_get_position(IRBuilder* b);
uint32_t ir_embed_lookup(IRBuilder* b, uint32_t token_id, uint32_t embed_table);
void     ir_temperature(IRBuilder* b, uint32_t logits, float temp);
uint32_t ir_logit_topk(IRBuilder* b, uint32_t logits, uint32_t k);
uint32_t ir_logit_topp(IRBuilder* b, uint32_t logits, float p);

/* ========================================================================
 * 8. CONTROL FLOW
 * ======================================================================== */

/* Decode loop: wraps the autoregressive generation */
uint32_t ir_loop_begin(IRBuilder* b, uint32_t max_iterations);
void     ir_loop_end(IRBuilder* b, uint32_t loop_token);

/* Conditional execution */
uint32_t ir_if_begin(IRBuilder* b, uint32_t predicate);
void     ir_if_end(IRBuilder* b, uint32_t if_token);

/* Loop control */
void     ir_break_loop(IRBuilder* b, uint32_t loop_token);
void     ir_continue_loop(IRBuilder* b, uint32_t loop_token);

/* ========================================================================
 * 9. WAVEFRONT OPERATIONS
 * ======================================================================== */

void     ir_wave_barrier(IRBuilder* b);
uint32_t ir_wave_reduce_sum(IRBuilder* b, uint32_t val);
uint32_t ir_wave_reduce_max(IRBuilder* b, uint32_t val);
uint32_t ir_wave_broadcast(IRBuilder* b, uint32_t val, uint32_t src_lane);

/* ========================================================================
 * 10. ADVANCED OPS
 * ======================================================================== */

uint32_t ir_flash_attn_fwd(IRBuilder* b, uint32_t q, uint32_t k, uint32_t v,
                           uint32_t seq_len, uint32_t head_dim);
uint32_t ir_rope_apply(IRBuilder* b, uint32_t q_or_k, uint32_t position);
uint32_t ir_grouped_matmul(IRBuilder* b, uint32_t* inputs, uint32_t* weights,
                           uint32_t num_groups);

/* ========================================================================
 * 11. MODEL CONFIGURATION
 * ======================================================================== */

void ir_set_model_config(IRBuilder* b, 
                         uint32_t max_seq_len,
                         uint32_t vocab_size,
                         uint32_t hidden_dim,
                         uint32_t num_heads,
                         uint32_t num_layers,
                         DataType compute_dtype,
                         DataType param_dtype);

void ir_set_exec_config(IRBuilder* b,
                        uint32_t wavefronts_per_block,
                        uint32_t sequences_per_wavefront);

/* ========================================================================
 * 12. KERNEL ARGUMENTS
 * ======================================================================== */

void ir_add_kernel_arg(IRBuilder* b, uint32_t tensor_id);

#ifdef __cplusplus
}
#endif

#endif /* IR_BUILDER_H */
