/**
 * ir_builder.c
 * 
 * IR Construction API Implementation.
 * 
 * This module provides the builder-pattern interface for constructing
 * GPU-Resident LLM programs. It manages SSA value allocation, instruction
 * emission, and program validation.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include "ir_builder.h"

/* ========================================================================
 * 1. BUILDER LIFECYCLE
 * ======================================================================== */

IRBuilder* ir_builder_create(const char* name) {
    IRBuilder* builder = (IRBuilder*)calloc(1, sizeof(IRBuilder));
    if (!builder) return NULL;

    builder->program = (IRProgram*)calloc(1, sizeof(IRProgram));
    if (!builder->program) {
        free(builder);
        return NULL;
    }

    strncpy(builder->program->name, name, sizeof(builder->program->name) - 1);
    builder->program->version = 1;
    builder->next_value_id = 1;  /* 0 reserved for NULL/void */
    builder->next_tensor_id = 0;
    builder->loop_depth = 0;
    builder->current_block = 0;
    builder->finalized = false;

    /* Default execution config for AMD GPUs */
    builder->program->exec_config.threads_per_wavefront = 64;
    builder->program->exec_config.wavefronts_per_block = 4;
    builder->program->exec_config.sequences_per_wavefront = 1;

    return builder;
}

void ir_builder_destroy(IRBuilder* builder) {
    if (!builder) return;
    if (builder->program) free(builder->program);
    free(builder);
}

IRProgram* ir_builder_finalize(IRBuilder* builder) {
    if (!builder || builder->finalized) return NULL;

    /* Validate the program */
    if (builder->loop_depth != 0) {
        fprintf(stderr, "IR Error: Unclosed loops detected\n");
        return NULL;
    }

    /* Ensure HALT at end */
    Instruction halt = {
        .opcode = OP_HALT,
        .result = 0,
        .num_operands = 0
    };
    if (builder->program->num_instructions < MAX_INSTRUCTIONS) {
        builder->program->instructions[builder->program->num_instructions++] = halt;
    }

    builder->finalized = true;
    IRProgram* result = builder->program;
    builder->program = NULL;  /* Transfer ownership */
    return result;
}

/* ========================================================================
 * 2. INTERNAL HELPERS
 * ======================================================================== */

static uint32_t alloc_value(IRBuilder* builder, ValueKind kind, DataType dtype) {
    if (builder->program->num_values >= MAX_VALUES) {
        fprintf(stderr, "IR Error: Max values exceeded\n");
        return 0;
    }
    uint32_t id = builder->next_value_id++;
    Value* v = &builder->program->values[builder->program->num_values++];
    v->id = id;
    v->kind = kind;
    v->dtype = dtype;
    v->tensor_idx = 0;
    return id;
}

static void emit_instr(IRBuilder* builder, Instruction* instr) {
    if (builder->program->num_instructions >= MAX_INSTRUCTIONS) {
        fprintf(stderr, "IR Error: Max instructions exceeded\n");
        return;
    }
    builder->program->instructions[builder->program->num_instructions++] = *instr;
}

static uint32_t emit_binary(IRBuilder* builder, OpCode op, 
                            uint32_t a, uint32_t b, DataType dtype) {
    uint32_t result = alloc_value(builder, VAL_SCALAR, dtype);
    Instruction instr = {
        .opcode = op,
        .result = result,
        .num_operands = 2,
        .operands = {a, b, 0, 0, 0, 0}
    };
    emit_instr(builder, &instr);
    return result;
}

static uint32_t emit_unary(IRBuilder* builder, OpCode op, 
                           uint32_t a, DataType dtype) {
    uint32_t result = alloc_value(builder, VAL_SCALAR, dtype);
    Instruction instr = {
        .opcode = op,
        .result = result,
        .num_operands = 1,
        .operands = {a, 0, 0, 0, 0, 0}
    };
    emit_instr(builder, &instr);
    return result;
}

/* ========================================================================
 * 3. VALUE CREATION
 * ======================================================================== */

uint32_t ir_const_f32(IRBuilder* b, float val) {
    uint32_t id = alloc_value(b, VAL_CONST_FLOAT, DTYPE_FP32);
    Value* v = &b->program->values[b->program->num_values - 1];
    v->const_val.f32_val = val;
    return id;
}

uint32_t ir_const_i32(IRBuilder* b, int32_t val) {
    uint32_t id = alloc_value(b, VAL_CONST_INT, DTYPE_INT32);
    Value* v = &b->program->values[b->program->num_values - 1];
    v->const_val.i32_val = val;
    return id;
}

uint32_t ir_tensor_declare(IRBuilder* b, const char* name, DataType dtype,
                           uint32_t ndims, const uint32_t* dims,
                           bool is_param, bool is_kv_cache) {
    if (b->program->num_tensors >= MAX_TENSORS) {
        fprintf(stderr, "IR Error: Max tensors exceeded\n");
        return 0;
    }

    uint32_t tensor_id = b->next_tensor_id++;
    TensorMeta* t = &b->program->tensors[b->program->num_tensors++];

    t->id = tensor_id;
    strncpy(t->name, name, sizeof(t->name) - 1);
    t->dtype = dtype;
    t->ndims = ndims;
    t->is_param = is_param;
    t->is_kv_cache = is_kv_cache;
    t->is_output = false;
    t->gpu_addr = 0;

    size_t total_size = 1;
    for (uint32_t i = 0; i < ndims && i < MAX_DIMS; i++) {
        t->dims[i] = dims[i];
        total_size *= dims[i];
    }

    /* Compute strides (row-major) */
    t->strides[ndims - 1] = 1;
    for (int i = (int)ndims - 2; i >= 0; i--) {
        t->strides[i] = t->strides[i + 1] * t->dims[i + 1];
    }

    t->size_bytes = total_size * dtype_size(dtype);

    /* Create a VAL_TENSOR value referencing this tensor */
    uint32_t val_id = alloc_value(b, VAL_TENSOR, dtype);
    Value* v = &b->program->values[b->program->num_values - 1];
    v->tensor_idx = tensor_id;

    return val_id;
}

/* ========================================================================
 * 4. SCALAR OPERATIONS
 * ======================================================================== */

uint32_t ir_add(IRBuilder* b, uint32_t a, uint32_t b_val) {
    return emit_binary(b, OP_ADD, a, b_val, DTYPE_FP32);
}

uint32_t ir_sub(IRBuilder* b, uint32_t a, uint32_t b_val) {
    return emit_binary(b, OP_SUB, a, b_val, DTYPE_FP32);
}

uint32_t ir_mul(IRBuilder* b, uint32_t a, uint32_t b_val) {
    return emit_binary(b, OP_MUL, a, b_val, DTYPE_FP32);
}

uint32_t ir_div(IRBuilder* b, uint32_t a, uint32_t b_val) {
    return emit_binary(b, OP_DIV, a, b_val, DTYPE_FP32);
}

uint32_t ir_exp(IRBuilder* b, uint32_t a) {
    return emit_unary(b, OP_EXP, a, DTYPE_FP32);
}

uint32_t ir_sqrt(IRBuilder* b, uint32_t a) {
    return emit_unary(b, OP_SQRT, a, DTYPE_FP32);
}

uint32_t ir_rsqrt(IRBuilder* b, uint32_t a) {
    return emit_unary(b, OP_RSQRT, a, DTYPE_FP32);
}

uint32_t ir_max(IRBuilder* b, uint32_t a, uint32_t b_val) {
    return emit_binary(b, OP_MAX, a, b_val, DTYPE_FP32);
}

uint32_t ir_min(IRBuilder* b, uint32_t a, uint32_t b_val) {
    return emit_binary(b, OP_MIN, a, b_val, DTYPE_FP32);
}

uint32_t ir_cast(IRBuilder* b, uint32_t a, DataType to_dtype) {
    return emit_unary(b, OP_CAST, a, to_dtype);
}

/* ========================================================================
 * 5. MEMORY OPERATIONS
 * ======================================================================== */

uint32_t ir_load(IRBuilder* b, uint32_t tensor_val, uint32_t* indices, uint32_t nidx) {
    uint32_t result = alloc_value(b, VAL_SCALAR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_LOAD,
        .result = result,
        .num_operands = 1 + nidx,
        .operands = {tensor_val, 0, 0, 0, 0, 0}
    };
    for (uint32_t i = 0; i < nidx && i < MAX_OPERANDS - 1; i++) {
        instr.operands[1 + i] = indices[i];
    }
    emit_instr(b, &instr);
    return result;
}

void ir_store(IRBuilder* b, uint32_t tensor_val, uint32_t* indices, 
              uint32_t nidx, uint32_t value) {
    Instruction instr = {
        .opcode = OP_STORE,
        .result = 0,
        .num_operands = 2 + nidx,
        .operands = {tensor_val, value, 0, 0, 0, 0}
    };
    for (uint32_t i = 0; i < nidx && i < MAX_OPERANDS - 2; i++) {
        instr.operands[2 + i] = indices[i];
    }
    emit_instr(b, &instr);
}

/* ========================================================================
 * 6. TENSOR OPERATIONS
 * ======================================================================== */

uint32_t ir_matmul(IRBuilder* b, uint32_t a, uint32_t b, uint32_t bias) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_MATMUL,
        .result = result,
        .num_operands = (bias != 0) ? 3 : 2,
        .operands = {a, b, bias, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_softmax(IRBuilder* b, uint32_t input, uint32_t axis) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_SOFTMAX,
        .result = result,
        .num_operands = 1,
        .operands = {input, 0, 0, 0, 0, 0}
    };
    instr.attr.softmax_attr.dim = axis;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_layernorm(IRBuilder* b, uint32_t input, uint32_t gamma, 
                      uint32_t beta, float eps) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_LAYERNORM,
        .result = result,
        .num_operands = 3,
        .operands = {input, gamma, beta, 0, 0, 0}
    };
    instr.attr.norm_attr.eps = eps;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_rmsnorm(IRBuilder* b, uint32_t input, uint32_t weight, float eps) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_RMSNORM,
        .result = result,
        .num_operands = 2,
        .operands = {input, weight, 0, 0, 0, 0}
    };
    instr.attr.norm_attr.eps = eps;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_gelu(IRBuilder* b, uint32_t input) {
    return emit_unary(b, OP_GELU, input, DTYPE_FP32);
}

uint32_t ir_silu(IRBuilder* b, uint32_t input) {
    return emit_unary(b, OP_SILU, input, DTYPE_FP32);
}

uint32_t ir_sum_reduce(IRBuilder* b, uint32_t input, uint32_t dim) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_SUM_REDUCE,
        .result = result,
        .num_operands = 1,
        .operands = {input, 0, 0, 0, 0, 0}
    };
    instr.attr.reduce_attr.dim = dim;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_max_reduce(IRBuilder* b, uint32_t input, uint32_t dim) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_MAX_REDUCE,
        .result = result,
        .num_operands = 1,
        .operands = {input, 0, 0, 0, 0, 0}
    };
    instr.attr.reduce_attr.dim = dim;
    emit_instr(b, &instr);
    return result;
}

/* ========================================================================
 * 7. DECODE-SPECIFIC OPERATIONS
 * ======================================================================== */

uint32_t ir_sample_token(IRBuilder* b, uint32_t logits, float temperature,
                         uint32_t top_k, float top_p) {
    uint32_t result = alloc_value(b, VAL_SCALAR, DTYPE_INT32);
    Instruction instr = {
        .opcode = OP_SAMPLE_TOKEN,
        .result = result,
        .num_operands = 1,
        .operands = {logits, 0, 0, 0, 0, 0}
    };
    instr.attr.sample_attr.temp = temperature;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_eos_check(IRBuilder* b, uint32_t token_id, uint32_t eos_token_id) {
    uint32_t result = alloc_value(b, VAL_PREDICATE, DTYPE_BOOL);
    Instruction instr = {
        .opcode = OP_EOS_CHECK,
        .result = result,
        .num_operands = 2,
        .operands = {token_id, eos_token_id, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

void ir_kv_cache_append(IRBuilder* b, uint32_t k_tensor, uint32_t v_tensor,
                        uint32_t layer_idx, uint32_t position) {
    Instruction instr = {
        .opcode = OP_KV_CACHE_APPEND,
        .result = 0,
        .num_operands = 4,
        .operands = {k_tensor, v_tensor, layer_idx, position, 0, 0}
    };
    emit_instr(b, &instr);
}

uint32_t ir_kv_cache_read(IRBuilder* b, uint32_t layer_idx, uint32_t head_idx,
                          uint32_t position, bool is_key) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_KV_CACHE_READ,
        .result = result,
        .num_operands = 3,
        .operands = {layer_idx, head_idx, position, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

void ir_update_position(IRBuilder* b, uint32_t pos_val) {
    Instruction instr = {
        .opcode = OP_UPDATE_POSITION,
        .result = 0,
        .num_operands = 1,
        .operands = {pos_val, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
}

uint32_t ir_get_position(IRBuilder* b) {
    uint32_t result = alloc_value(b, VAL_SCALAR, DTYPE_INT32);
    Instruction instr = {
        .opcode = OP_GET_POSITION,
        .result = result,
        .num_operands = 0
    };
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_embed_lookup(IRBuilder* b, uint32_t token_id, uint32_t embed_table) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_EMBED_LOOKUP,
        .result = result,
        .num_operands = 2,
        .operands = {token_id, embed_table, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

void ir_temperature(IRBuilder* b, uint32_t logits, float temp) {
    Instruction instr = {
        .opcode = OP_TEMPERATURE,
        .result = 0,
        .num_operands = 1,
        .operands = {logits, 0, 0, 0, 0, 0}
    };
    instr.attr.sample_attr.temp = temp;
    emit_instr(b, &instr);
}

uint32_t ir_logit_topk(IRBuilder* b, uint32_t logits, uint32_t k) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_LOGIT_TOPK,
        .result = result,
        .num_operands = 1,
        .operands = {logits, 0, 0, 0, 0, 0}
    };
    instr.attr.topk_attr.k = k;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_logit_topp(IRBuilder* b, uint32_t logits, float p) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_LOGIT_TOPP,
        .result = result,
        .num_operands = 1,
        .operands = {logits, 0, 0, 0, 0, 0}
    };
    instr.attr.topp_attr.p = p;
    emit_instr(b, &instr);
    return result;
}

/* ========================================================================
 * 8. CONTROL FLOW
 * ======================================================================== */

uint32_t ir_loop_begin(IRBuilder* b, uint32_t max_iterations) {
    uint32_t token = alloc_value(b, VAL_LABEL, DTYPE_INT32);
    Instruction instr = {
        .opcode = OP_LOOP_BEGIN,
        .result = token,
        .num_operands = 0
    };
    instr.attr.loop_attr.max_iters = max_iterations;
    emit_instr(b, &instr);
    b->loop_depth++;
    return token;
}

void ir_loop_end(IRBuilder* b, uint32_t loop_token) {
    Instruction instr = {
        .opcode = OP_LOOP_END,
        .result = 0,
        .num_operands = 1,
        .operands = {loop_token, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    if (b->loop_depth > 0) b->loop_depth--;
}

uint32_t ir_if_begin(IRBuilder* b, uint32_t predicate) {
    uint32_t token = alloc_value(b, VAL_LABEL, DTYPE_INT32);
    Instruction instr = {
        .opcode = OP_IF_BEGIN,
        .result = token,
        .num_operands = 1,
        .operands = {predicate, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return token;
}

void ir_if_end(IRBuilder* b, uint32_t if_token) {
    Instruction instr = {
        .opcode = OP_IF_END,
        .result = 0,
        .num_operands = 1,
        .operands = {if_token, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
}

void ir_break_loop(IRBuilder* b, uint32_t loop_token) {
    Instruction instr = {
        .opcode = OP_BREAK,
        .result = 0,
        .num_operands = 1,
        .operands = {loop_token, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
}

void ir_continue_loop(IRBuilder* b, uint32_t loop_token) {
    Instruction instr = {
        .opcode = OP_CONTINUE,
        .result = 0,
        .num_operands = 1,
        .operands = {loop_token, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
}

/* ========================================================================
 * 9. WAVEFRONT OPERATIONS
 * ======================================================================== */

void ir_wave_barrier(IRBuilder* b) {
    Instruction instr = {
        .opcode = OP_WAVE_BARRIER,
        .result = 0,
        .num_operands = 0
    };
    emit_instr(b, &instr);
}

uint32_t ir_wave_reduce_sum(IRBuilder* b, uint32_t val) {
    uint32_t result = alloc_value(b, VAL_SCALAR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_WAVE_REDUCE_SUM,
        .result = result,
        .num_operands = 1,
        .operands = {val, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_wave_reduce_max(IRBuilder* b, uint32_t val) {
    uint32_t result = alloc_value(b, VAL_SCALAR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_WAVE_REDUCE_MAX,
        .result = result,
        .num_operands = 1,
        .operands = {val, 0, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_wave_broadcast(IRBuilder* b, uint32_t val, uint32_t src_lane) {
    uint32_t result = alloc_value(b, VAL_SCALAR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_WAVE_BROADCAST,
        .result = result,
        .num_operands = 2,
        .operands = {val, src_lane, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

/* ========================================================================
 * 10. ADVANCED OPS
 * ======================================================================== */

uint32_t ir_flash_attn_fwd(IRBuilder* b, uint32_t q, uint32_t k, uint32_t v,
                           uint32_t seq_len, uint32_t head_dim) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_FLASH_ATTN_FWD,
        .result = result,
        .num_operands = 3,
        .operands = {q, k, v, 0, 0, 0}
    };
    instr.attr.attn_attr.seq_len = seq_len;
    instr.attr.attn_attr.head_dim = head_dim;
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_rope_apply(IRBuilder* b, uint32_t q_or_k, uint32_t position) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_ROPE_APPLY,
        .result = result,
        .num_operands = 2,
        .operands = {q_or_k, position, 0, 0, 0, 0}
    };
    emit_instr(b, &instr);
    return result;
}

uint32_t ir_grouped_matmul(IRBuilder* b, uint32_t* inputs, uint32_t* weights,
                           uint32_t num_groups) {
    uint32_t result = alloc_value(b, VAL_TENSOR, DTYPE_FP32);
    Instruction instr = {
        .opcode = OP_GROUPED_MATMUL,
        .result = result,
        .num_operands = num_groups * 2,
    };
    for (uint32_t i = 0; i < num_groups && i < MAX_OPERANDS / 2; i++) {
        instr.operands[i * 2] = inputs[i];
        instr.operands[i * 2 + 1] = weights[i];
    }
    emit_instr(b, &instr);
    return result;
}

/* ========================================================================
 * 11. CONFIGURATION
 * ======================================================================== */

void ir_set_model_config(IRBuilder* b, 
                         uint32_t max_seq_len,
                         uint32_t vocab_size,
                         uint32_t hidden_dim,
                         uint32_t num_heads,
                         uint32_t num_layers,
                         DataType compute_dtype,
                         DataType param_dtype) {
    b->program->model_config.max_seq_length = max_seq_len;
    b->program->model_config.vocab_size = vocab_size;
    b->program->model_config.hidden_dim = hidden_dim;
    b->program->model_config.num_heads = num_heads;
    b->program->model_config.num_layers = num_layers;
    b->program->model_config.head_dim = hidden_dim / num_heads;
    b->program->model_config.compute_dtype = compute_dtype;
    b->program->model_config.param_dtype = param_dtype;
    b->program->model_config.use_kv_cache = true;
    b->program->model_config.use_flash_attention = true;
}

void ir_set_exec_config(IRBuilder* b,
                        uint32_t wavefronts_per_block,
                        uint32_t sequences_per_wavefront) {
    b->program->exec_config.wavefronts_per_block = wavefronts_per_block;
    b->program->exec_config.sequences_per_wavefront = sequences_per_wavefront;
    b->program->exec_config.threads_per_wavefront = 64;  /* AMD fixed */
}

void ir_add_kernel_arg(IRBuilder* b, uint32_t tensor_id) {
    if (b->program->num_kernel_args < MAX_KERNEL_ARGS) {
        b->program->kernel_arg_tensor_ids[b->program->num_kernel_args++] = tensor_id;
    }
}

/* ========================================================================
 * 12. DEBUG OUTPUT
 * ======================================================================== */

static const char* opcode_name(OpCode op) {
    switch (op) {
        case OP_ADD: return "ADD";
        case OP_SUB: return "SUB";
        case OP_MUL: return "MUL";
        case OP_DIV: return "DIV";
        case OP_EXP: return "EXP";
        case OP_LOG: return "LOG";
        case OP_SQRT: return "SQRT";
        case OP_RSQRT: return "RSQRT";
        case OP_MAX: return "MAX";
        case OP_MIN: return "MIN";
        case OP_CAST: return "CAST";
        case OP_LOAD: return "LOAD";
        case OP_STORE: return "STORE";
        case OP_MATMUL: return "MATMUL";
        case OP_SOFTMAX: return "SOFTMAX";
        case OP_LAYERNORM: return "LAYERNORM";
        case OP_RMSNORM: return "RMSNORM";
        case OP_GELU: return "GELU";
        case OP_SILU: return "SILU";
        case OP_SUM_REDUCE: return "SUM_REDUCE";
        case OP_MAX_REDUCE: return "MAX_REDUCE";
        case OP_SAMPLE_TOKEN: return "SAMPLE_TOKEN";
        case OP_EOS_CHECK: return "EOS_CHECK";
        case OP_KV_CACHE_APPEND: return "KV_CACHE_APPEND";
        case OP_KV_CACHE_READ: return "KV_CACHE_READ";
        case OP_UPDATE_POSITION: return "UPDATE_POSITION";
        case OP_GET_POSITION: return "GET_POSITION";
        case OP_EMBED_LOOKUP: return "EMBED_LOOKUP";
        case OP_TEMPERATURE: return "TEMPERATURE";
        case OP_LOGIT_TOPK: return "LOGIT_TOPK";
        case OP_LOGIT_TOPP: return "LOGIT_TOPP";
        case OP_LOOP_BEGIN: return "LOOP_BEGIN";
        case OP_LOOP_END: return "LOOP_END";
        case OP_IF_BEGIN: return "IF_BEGIN";
        case OP_IF_END: return "IF_END";
        case OP_BREAK: return "BREAK";
        case OP_CONTINUE: return "CONTINUE";
        case OP_WAVE_BARRIER: return "WAVE_BARRIER";
        case OP_WAVE_REDUCE_SUM: return "WAVE_REDUCE_SUM";
        case OP_WAVE_REDUCE_MAX: return "WAVE_REDUCE_MAX";
        case OP_WAVE_BROADCAST: return "WAVE_BROADCAST";
        case OP_FLASH_ATTN_FWD: return "FLASH_ATTN_FWD";
        case OP_ROPE_APPLY: return "ROPE_APPLY";
        case OP_GROUPED_MATMUL: return "GROUPED_MATMUL";
        case OP_NOP: return "NOP";
        case OP_HALT: return "HALT";
        default: return "UNKNOWN";
    }
}

void ir_program_dump(const IRProgram* prog, FILE* out) {
    if (!prog || !out) return;

    fprintf(out, "\n");
    fprintf(out, "╔══════════════════════════════════════════════════════════════════════╗\n");
    fprintf(out, "║           GPU-RESIDENT LLM COMPILER - IR PROGRAM DUMP               ║\n");
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");
    fprintf(out, "║ Program: %-59s ║\n", prog->name);
    fprintf(out, "║ Version: %-59d ║\n", prog->version);
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");

    /* Model config */
    fprintf(out, "║ MODEL CONFIGURATION                                                  ║\n");
    fprintf(out, "║   Max Seq Length: %-6d  Vocab Size: %-8d  Hidden Dim: %-6d   ║\n",
            prog->model_config.max_seq_length,
            prog->model_config.vocab_size,
            prog->model_config.hidden_dim);
    fprintf(out, "║   Num Heads: %-6d       Num Layers: %-6d   Head Dim: %-6d     ║\n",
            prog->model_config.num_heads,
            prog->model_config.num_layers,
            prog->model_config.head_dim);
    fprintf(out, "║   Compute DType: %-3s    Param DType: %-3s                        ║\n",
            prog->model_config.compute_dtype == DTYPE_FP32 ? "FP32" :
            prog->model_config.compute_dtype == DTYPE_FP16 ? "FP16" : "BF16",
            prog->model_config.param_dtype == DTYPE_FP32 ? "FP32" :
            prog->model_config.param_dtype == DTYPE_FP16 ? "FP16" : "BF16");
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");

    /* Execution config */
    fprintf(out, "║ EXECUTION CONFIGURATION                                              ║\n");
    fprintf(out, "║   Wavefronts/Block: %-3d  Sequences/Wavefront: %-3d                 ║\n",
            prog->exec_config.wavefronts_per_block,
            prog->exec_config.sequences_per_wavefront);
    fprintf(out, "║   Threads/Wavefront: %-3d (AMD GCN/CDNA standard)                   ║\n",
            prog->exec_config.threads_per_wavefront);
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");

    /* Tensors */
    fprintf(out, "║ TENSORS (%-4d)                                                       ║\n", prog->num_tensors);
    for (uint32_t i = 0; i < prog->num_tensors; i++) {
        const TensorMeta* t = &prog->tensors[i];
        fprintf(out, "║   [%2d] %-20s ", t->id, t->name);
        fprintf(out, "DType: %-4s  Dims: [", 
                t->dtype == DTYPE_FP32 ? "FP32" :
                t->dtype == DTYPE_FP16 ? "FP16" :
                t->dtype == DTYPE_BF16 ? "BF16" :
                t->dtype == DTYPE_INT32 ? "I32" : "I8");
        for (uint32_t d = 0; d < t->ndims; d++) {
            fprintf(out, "%d%s", t->dims[d], d < t->ndims - 1 ? ", " : "");
        }
        fprintf(out, "]  Size: %lu B  %s%s%s\n",
                (unsigned long)t->size_bytes,
                t->is_param ? "[PARAM] " : "",
                t->is_kv_cache ? "[KV] " : "",
                t->is_output ? "[OUT]" : "");
    }
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");

    /* Values */
    fprintf(out, "║ VALUES (%-5d)                                                       ║\n", prog->num_values);
    fprintf(out, "║   (SSA value table with %d entries)                                 ║\n", prog->num_values);
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");

    /* Instructions */
    fprintf(out, "║ INSTRUCTIONS (%-5d)                                                 ║\n", prog->num_instructions);
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");

    int indent = 0;
    for (uint32_t i = 0; i < prog->num_instructions; i++) {
        const Instruction* instr = &prog->instructions[i];

        if (instr->opcode == OP_LOOP_END || instr->opcode == OP_IF_END) indent--;
        if (indent < 0) indent = 0;

        fprintf(out, "║ %4d  ", i);
        for (int s = 0; s < indent; s++) fprintf(out, "  ");

        if (instr->result != 0) {
            fprintf(out, "v%-4d = ", instr->result);
        } else {
            fprintf(out, "        ");
        }

        fprintf(out, "%-18s", opcode_name(instr->opcode));

        if (instr->num_operands > 0) {
            fprintf(out, "  ");
            for (uint32_t o = 0; o < instr->num_operands; o++) {
                fprintf(out, "v%-4d ", instr->operands[o]);
            }
        }

        /* Attributes */
        switch (instr->opcode) {
            case OP_SOFTMAX:
            case OP_SUM_REDUCE:
            case OP_MAX_REDUCE:
                fprintf(out, "[dim=%d]", instr->attr.reduce_attr.dim);
                break;
            case OP_LAYERNORM:
            case OP_RMSNORM:
                fprintf(out, "[eps=%.6f]", instr->attr.norm_attr.eps);
                break;
            case OP_SAMPLE_TOKEN:
            case OP_TEMPERATURE:
                fprintf(out, "[temp=%.3f]", instr->attr.sample_attr.temp);
                break;
            case OP_LOGIT_TOPK:
                fprintf(out, "[k=%d]", instr->attr.topk_attr.k);
                break;
            case OP_LOGIT_TOPP:
                fprintf(out, "[p=%.3f]", instr->attr.topp_attr.p);
                break;
            case OP_LOOP_BEGIN:
                fprintf(out, "[max_iter=%d]", instr->attr.loop_attr.max_iters);
                break;
            case OP_FLASH_ATTN_FWD:
                fprintf(out, "[seq=%d, head_dim=%d]", 
                        instr->attr.attn_attr.seq_len,
                        instr->attr.attn_attr.head_dim);
                break;
            default: break;
        }

        fprintf(out, "\n");

        if (instr->opcode == OP_LOOP_BEGIN || instr->opcode == OP_IF_BEGIN) indent++;
    }

    fprintf(out, "╚══════════════════════════════════════════════════════════════════════╝\n");
    fprintf(out, "\n");
}
