/**
 * decode_setup.c
 * 
 * Host-side API Implementation for GPU-Resident LLM Inference.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "decode_setup.h"
#include "gpu_runtime.h"

/* ========================================================================
 * 1. PRE-DEFINED MODEL CONFIGURATIONS
 * ======================================================================== */

static const ModelConfig g_llama2_7b = {
    .arch = MODEL_ARCH_LLAMA,
    .vocab_size = 32000,
    .hidden_dim = 4096,
    .intermediate_dim = 11008,
    .num_layers = 32,
    .num_heads = 32,
    .num_kv_heads = 32,
    .head_dim = 128,
    .max_seq_length = 4096,
    .rope_theta = 10000,
    .use_gated_ffn = true,
    .use_rmsnorm = true,
    .rmsnorm_eps = 1e-5f,
    .weight_dtype = DTYPE_FP16,
    .compute_dtype = DTYPE_FP32
};

static const ModelConfig g_llama3_8b = {
    .arch = MODEL_ARCH_LLAMA3,
    .vocab_size = 128256,
    .hidden_dim = 4096,
    .intermediate_dim = 14336,
    .num_layers = 32,
    .num_heads = 32,
    .num_kv_heads = 8,      /* GQA */
    .head_dim = 128,
    .max_seq_length = 8192,
    .rope_theta = 500000,
    .use_gated_ffn = true,
    .use_rmsnorm = true,
    .rmsnorm_eps = 1e-5f,
    .weight_dtype = DTYPE_BF16,
    .compute_dtype = DTYPE_FP32
};

static const ModelConfig g_mistral_7b = {
    .arch = MODEL_ARCH_MISTRAL,
    .vocab_size = 32000,
    .hidden_dim = 4096,
    .intermediate_dim = 14336,
    .num_layers = 32,
    .num_heads = 32,
    .num_kv_heads = 8,      /* GQA */
    .head_dim = 128,
    .max_seq_length = 8192,
    .rope_theta = 10000,
    .use_gated_ffn = true,
    .use_rmsnorm = true,
    .rmsnorm_eps = 1e-5f,
    .weight_dtype = DTYPE_FP16,
    .compute_dtype = DTYPE_FP32
};

static const ModelConfig g_tiny_test = {
    .arch = MODEL_ARCH_CUSTOM,
    .vocab_size = 256,
    .hidden_dim = 64,
    .intermediate_dim = 128,
    .num_layers = 2,
    .num_heads = 4,
    .num_kv_heads = 4,
    .head_dim = 16,
    .max_seq_length = 128,
    .rope_theta = 10000,
    .use_gated_ffn = false,
    .use_rmsnorm = true,
    .rmsnorm_eps = 1e-5f,
    .weight_dtype = DTYPE_FP32,
    .compute_dtype = DTYPE_FP32
};

const ModelConfig* decode_get_model_config(ModelArchitecture arch) {
    switch (arch) {
        case MODEL_ARCH_LLAMA:  return &g_llama2_7b;
        case MODEL_ARCH_LLAMA3: return &g_llama3_8b;
        case MODEL_ARCH_MISTRAL: return &g_mistral_7b;
        case MODEL_ARCH_CUSTOM:  return &g_tiny_test;
        default: return &g_tiny_test;
    }
}

/* ========================================================================
 * 2. IR PROGRAM GENERATION
 * ======================================================================== */

/* 
 * Build a complete IR program for transformer decode.
 * This generates the instruction stream that the GPU interpreter
 * or specialized kernel will execute.
 */
static IRProgram* build_decode_ir(const ModelConfig* config) {
    IRBuilder* builder = ir_builder_create("transformer_decode");
    if (!builder) return NULL;

    /* Set configurations */
    ir_set_model_config(builder,
                        config->max_seq_length,
                        config->vocab_size,
                        config->hidden_dim,
                        config->num_heads,
                        config->num_layers,
                        config->compute_dtype,
                        config->weight_dtype);

    ir_set_exec_config(builder, 4, 1);  /* 4 wavefronts per block, 1 seq per wavefront */

    /* Declare tensors */
    uint32_t embed_dims[2] = {config->vocab_size, config->hidden_dim};
    uint32_t v_embed = ir_tensor_declare(builder, "embed_table", config->weight_dtype,
                                          2, embed_dims, true, false);

    uint32_t lm_head_dims[2] = {config->vocab_size, config->hidden_dim};
    uint32_t v_lm_head = ir_tensor_declare(builder, "lm_head", config->weight_dtype,
                                           2, lm_head_dims, true, false);

    uint32_t norm_dims[1] = {config->hidden_dim};
    uint32_t v_norm_final = ir_tensor_declare(builder, "norm_final", config->weight_dtype,
                                               1, norm_dims, true, false);

    uint32_t hidden_dims[1] = {config->hidden_dim};
    uint32_t v_hidden = ir_tensor_declare(builder, "hidden_states", config->compute_dtype,
                                          1, hidden_dims, false, false);

    uint32_t logits_dims[1] = {config->vocab_size};
    uint32_t v_logits = ir_tensor_declare(builder, "logits", config->compute_dtype,
                                          1, logits_dims, false, false);

    /* KV cache tensors */
    uint32_t kv_dims[4] = {config->num_layers, config->max_seq_length, 
                           config->num_kv_heads, config->head_dim};
    uint32_t v_kv_k = ir_tensor_declare(builder, "kv_cache_k", config->compute_dtype,
                                        4, kv_dims, false, true);
    uint32_t v_kv_v = ir_tensor_declare(builder, "kv_cache_v", config->compute_dtype,
                                        4, kv_dims, false, true);

    /* Add as kernel arguments */
    ir_add_kernel_arg(builder, v_embed);
    ir_add_kernel_arg(builder, v_lm_head);
    ir_add_kernel_arg(builder, v_norm_final);
    ir_add_kernel_arg(builder, v_kv_k);
    ir_add_kernel_arg(builder, v_kv_v);

    /* Declare layer weights (simplified - in production, loop over layers) */
    uint32_t wq_dims[2] = {config->hidden_dim, config->hidden_dim};
    uint32_t v_wq = ir_tensor_declare(builder, "w_q", config->weight_dtype,
                                      2, wq_dims, true, false);
    uint32_t v_wo = ir_tensor_declare(builder, "w_o", config->weight_dtype,
                                      2, wq_dims, true, false);

    uint32_t ffn_gate_dims[2] = {config->hidden_dim, config->intermediate_dim};
    uint32_t v_w_gate = ir_tensor_declare(builder, "w_gate", config->weight_dtype,
                                          2, ffn_gate_dims, true, false);
    uint32_t v_w_up = ir_tensor_declare(builder, "w_up", config->weight_dtype,
                                        2, ffn_gate_dims, true, false);

    uint32_t ffn_down_dims[2] = {config->intermediate_dim, config->hidden_dim};
    uint32_t v_w_down = ir_tensor_declare(builder, "w_down", config->weight_dtype,
                                          2, ffn_down_dims, true, false);

    /* Constants */
    uint32_t c_zero = ir_const_i32(builder, 0);
    uint32_t c_one = ir_const_i32(builder, 1);
    uint32_t c_temp = ir_const_f32(builder, 1.0f);  /* Default temperature */
    uint32_t c_topk = ir_const_i32(builder, 50);

    /* Decode loop */
    uint32_t loop_token = ir_loop_begin(builder, config->max_seq_length);

    /* Get current position */
    uint32_t v_pos = ir_get_position(builder);

    /* Embedding lookup: hidden = embed_table[current_token] */
    uint32_t v_current_token = ir_get_position(builder);  /* Simplified */
    uint32_t v_embedded = ir_embed_lookup(builder, v_current_token, v_embed);

    /* Store to hidden states */
    /* ir_store(builder, v_hidden, &c_zero, 1, v_embedded); */

    /* Transformer layers (simplified - one representative layer) */
    /* In production: loop over all layers with full weight tensors */

    /* Attention: Q = hidden @ W_Q */
    uint32_t v_q = ir_matmul(builder, v_hidden, v_wq, 0);

    /* KV cache append */
    ir_kv_cache_append(builder, v_q, v_q, c_zero, v_pos);

    /* Attention output */
    uint32_t v_attn = ir_matmul(builder, v_q, v_wo, 0);

    /* Residual add */
    uint32_t v_res1 = ir_add(builder, v_hidden, v_attn);

    /* FFN: gate = silu(residual @ W_gate) */
    uint32_t v_gate = ir_matmul(builder, v_res1, v_w_gate, 0);
    uint32_t v_gate_act = ir_silu(builder, v_gate);

    /* FFN: up = residual @ W_up */
    uint32_t v_up = ir_matmul(builder, v_res1, v_w_up, 0);

    /* FFN: multiply gate and up */
    uint32_t v_ffn_mid = ir_mul(builder, v_gate_act, v_up);

    /* FFN: down projection */
    uint32_t v_ffn_out = ir_matmul(builder, v_ffn_mid, v_w_down, 0);

    /* Final residual */
    uint32_t v_final_hidden = ir_add(builder, v_res1, v_ffn_out);

    /* Final RMSNorm */
    uint32_t v_normed = ir_rmsnorm(builder, v_final_hidden, v_norm_final, 1e-5f);

    /* LM Head: logits = normed @ W_lm_head^T */
    uint32_t v_logits_out = ir_matmul(builder, v_normed, v_lm_head, 0);

    /* Temperature scaling */
    ir_temperature(builder, v_logits_out, 1.0f);

    /* Top-k filtering */
    uint32_t v_filtered = ir_logit_topk(builder, v_logits_out, 50);

    /* Softmax */
    uint32_t v_probs = ir_softmax(builder, v_filtered, 0);

    /* Sample token */
    uint32_t v_next_token = ir_sample_token(builder, v_probs, 1.0f, 50, 0.9f);

    /* EOS check */
    uint32_t v_eos = ir_eos_check(builder, v_next_token, c_zero);

    /* If EOS, break loop */
    uint32_t if_token = ir_if_begin(builder, v_eos);
    ir_break_loop(builder, loop_token);
    ir_if_end(builder, if_token);

    /* Update position */
    uint32_t v_new_pos = ir_add(builder, v_pos, c_one);
    ir_update_position(builder, v_new_pos);

    /* Loop end */
    ir_loop_end(builder, loop_token);

    return ir_builder_finalize(builder);
}

/* ========================================================================
 * 3. SESSION IMPLEMENTATION
 * ======================================================================== */

DecodeSession* decode_session_create(const ModelConfig* config, int gpu_device) {
    if (!config) return NULL;

    DecodeSession* session = (DecodeSession*)calloc(1, sizeof(DecodeSession));
    if (!session) return NULL;

    memcpy(&session->model, config, sizeof(ModelConfig));
    session->gpu_device_id = gpu_device;
    session->temperature = 1.0f;
    session->top_k = 50;
    session->top_p = 0.9f;
    session->max_new_tokens = 128;
    session->eos_token_id = 2;  /* Common EOS token */
    session->use_interpreter = false;  /* Use specialized kernel by default */
    session->use_flash_attention = true;

    /* Build IR program */
    session->ir_program = build_decode_ir(config);
    if (!session->ir_program) {
        fprintf(stderr, "Decode Setup: Failed to build IR program\n");
        free(session);
        return NULL;
    }

    /* Initialize GPU runtime */
    if (gpu_runtime_init(gpu_device) != ROC_OK) {
        fprintf(stderr, "Decode Setup: Failed to initialize GPU runtime\n");
        ir_builder_destroy((IRBuilder*)session->ir_program);  /* Cast for cleanup */
        free(session);
        return NULL;
    }

    /* Create HIP stream */
    session->hip_stream = gpu_runtime_create_stream();
    if (!session->hip_stream) {
        fprintf(stderr, "Decode Setup: Failed to create stream\n");
        gpu_runtime_shutdown();
        free(session);
        return NULL;
    }

    /* Allocate GPU memory for KV cache */
    size_t kv_cache_size = (size_t)config->num_layers * config->max_seq_length 
                          * config->num_kv_heads * config->head_dim 
                          * dtype_size(config->compute_dtype);

    session->gpu_kv_cache_k = gpu_runtime_alloc(kv_cache_size);
    session->gpu_kv_cache_v = gpu_runtime_alloc(kv_cache_size);

    if (!session->gpu_kv_cache_k || !session->gpu_kv_cache_v) {
        fprintf(stderr, "Decode Setup: Failed to allocate KV cache\n");
        decode_session_destroy(session);
        return NULL;
    }

    /* Allocate output buffers */
    size_t output_size = config->max_seq_length * sizeof(uint32_t);
    session->gpu_output_tokens = gpu_runtime_alloc(output_size);
    session->gpu_output_length = gpu_runtime_alloc(sizeof(uint32_t));
    session->host_output_tokens = (uint32_t*)malloc(output_size);
    session->host_output_length = (uint32_t*)malloc(sizeof(uint32_t));

    if (!session->gpu_output_tokens || !session->host_output_tokens) {
        fprintf(stderr, "Decode Setup: Failed to allocate output buffers\n");
        decode_session_destroy(session);
        return NULL;
    }

    /* Allocate layer weight pointer array */
    session->gpu_layer_weights = (void**)calloc(config->num_layers * 8, sizeof(void*));

    return session;
}

void decode_session_destroy(DecodeSession* session) {
    if (!session) return;

    /* Free GPU memory */
    if (session->gpu_embed_table) gpu_runtime_free(session->gpu_embed_table);
    if (session->gpu_lm_head) gpu_runtime_free(session->gpu_lm_head);
    if (session->gpu_norm_final) gpu_runtime_free(session->gpu_norm_final);
    if (session->gpu_kv_cache_k) gpu_runtime_free(session->gpu_kv_cache_k);
    if (session->gpu_kv_cache_v) gpu_runtime_free(session->gpu_kv_cache_v);
    if (session->gpu_output_tokens) gpu_runtime_free(session->gpu_output_tokens);
    if (session->gpu_output_length) gpu_runtime_free(session->gpu_output_length);

    /* Free layer weights */
    if (session->gpu_layer_weights) {
        /* In production, track and free individual layer weights */
        free(session->gpu_layer_weights);
    }

    /* Free host buffers */
    free(session->host_output_tokens);
    free(session->host_output_length);

    /* Destroy stream */
    if (session->hip_stream) {
        gpu_runtime_destroy_stream(session->hip_stream);
    }

    /* Free IR program */
    if (session->ir_program) {
        free(session->ir_program);
    }

    gpu_runtime_shutdown();
    free(session);
}

/* ========================================================================
 * 4. WEIGHT LOADING
 * ======================================================================== */

RocStatus decode_load_weights(DecodeSession* session,
                               const void* embed_table,
                               const void* lm_head,
                               const void* norm_final_weight) {
    if (!session || !embed_table || !lm_head) {
        return ROC_ERROR_INVALID_IR;
    }

    const ModelConfig* cfg = &session->model;

    /* Embedding table */
    size_t embed_size = (size_t)cfg->vocab_size * cfg->hidden_dim 
                        * dtype_size(cfg->weight_dtype);
    session->gpu_embed_table = gpu_runtime_alloc(embed_size);
    if (!session->gpu_embed_table) return ROC_ERROR_OUT_OF_MEMORY;
    gpu_runtime_memcpy_h2d(session->gpu_embed_table, embed_table, embed_size, session->hip_stream);

    /* LM head */
    size_t lm_head_size = embed_size;  /* Same shape as embed table (often tied) */
    session->gpu_lm_head = gpu_runtime_alloc(lm_head_size);
    if (!session->gpu_lm_head) return ROC_ERROR_OUT_OF_MEMORY;
    gpu_runtime_memcpy_h2d(session->gpu_lm_head, lm_head, lm_head_size, session->hip_stream);

    /* Final norm */
    size_t norm_size = cfg->hidden_dim * dtype_size(cfg->weight_dtype);
    session->gpu_norm_final = gpu_runtime_alloc(norm_size);
    if (!session->gpu_norm_final) return ROC_ERROR_OUT_OF_MEMORY;
    gpu_runtime_memcpy_h2d(session->gpu_norm_final, norm_final_weight, norm_size, session->hip_stream);

    return ROC_OK;
}

RocStatus decode_load_layer_weights(DecodeSession* session,
                                     uint32_t layer_idx,
                                     const void* w_q, const void* w_k,
                                     const void* w_v, const void* w_o,
                                     const void* w_gate, const void* w_up,
                                     const void* w_down,
                                     const void* norm1_weight,
                                     const void* norm2_weight) {
    if (!session || layer_idx >= session->model.num_layers) {
        return ROC_ERROR_INVALID_IR;
    }

    const ModelConfig* cfg = &session->model;
    size_t weight_dtype_size = dtype_size(cfg->weight_dtype);

    /* Helper to allocate and copy a weight tensor */
    #define LOAD_WEIGHT(ptr, size) \
        do { \
            void* gpu_ptr = gpu_runtime_alloc(size); \
            if (!gpu_ptr) return ROC_ERROR_OUT_OF_MEMORY; \
            gpu_runtime_memcpy_h2d(gpu_ptr, ptr, size, session->hip_stream); \
            ptr = gpu_ptr; \
        } while(0)

    size_t attn_weight_size = (size_t)cfg->hidden_dim * cfg->hidden_dim * weight_dtype_size;
    size_t ffn_gate_size = (size_t)cfg->hidden_dim * cfg->intermediate_dim * weight_dtype_size;
    size_t ffn_down_size = (size_t)cfg->intermediate_dim * cfg->hidden_dim * weight_dtype_size;
    size_t norm_size = cfg->hidden_dim * weight_dtype_size;

    /* Allocate and copy each weight */
    void* gpu_wq = gpu_runtime_alloc(attn_weight_size);
    void* gpu_wk = gpu_runtime_alloc(attn_weight_size);
    void* gpu_wv = gpu_runtime_alloc(attn_weight_size);
    void* gpu_wo = gpu_runtime_alloc(attn_weight_size);
    void* gpu_w_gate = gpu_runtime_alloc(ffn_gate_size);
    void* gpu_w_up = gpu_runtime_alloc(ffn_gate_size);
    void* gpu_w_down = gpu_runtime_alloc(ffn_down_size);
    void* gpu_norm1 = gpu_runtime_alloc(norm_size);
    void* gpu_norm2 = gpu_runtime_alloc(norm_size);

    if (!gpu_wq || !gpu_wk || !gpu_wv || !gpu_wo || 
        !gpu_w_gate || !gpu_w_up || !gpu_w_down ||
        !gpu_norm1 || !gpu_norm2) {
        return ROC_ERROR_OUT_OF_MEMORY;
    }

    gpu_runtime_memcpy_h2d(gpu_wq, w_q, attn_weight_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_wk, w_k, attn_weight_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_wv, w_v, attn_weight_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_wo, w_o, attn_weight_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_w_gate, w_gate, ffn_gate_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_w_up, w_up, ffn_gate_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_w_down, w_down, ffn_down_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_norm1, norm1_weight, norm_size, session->hip_stream);
    gpu_runtime_memcpy_h2d(gpu_norm2, norm2_weight, norm_size, session->hip_stream);

    /* Store pointers in session */
    uint32_t base = layer_idx * 8;
    session->gpu_layer_weights[base + 0] = gpu_wq;
    session->gpu_layer_weights[base + 1] = gpu_wk;
    session->gpu_layer_weights[base + 2] = gpu_wv;
    session->gpu_layer_weights[base + 3] = gpu_wo;
    session->gpu_layer_weights[base + 4] = gpu_w_gate;
    session->gpu_layer_weights[base + 5] = gpu_w_up;
    session->gpu_layer_weights[base + 6] = gpu_w_down;
    session->gpu_layer_weights[base + 7] = gpu_norm1;  /* norm2 stored separately */

    #undef LOAD_WEIGHT

    return ROC_OK;
}

/* ========================================================================
 * 5. DECODE PARAMETERS
 * ======================================================================== */

void decode_set_temperature(DecodeSession* session, float temp) {
    if (session && temp > 0.0f) session->temperature = temp;
}

void decode_set_topk(DecodeSession* session, uint32_t k) {
    if (session) session->top_k = k;
}

void decode_set_topp(DecodeSession* session, float p) {
    if (session && p > 0.0f && p <= 1.0f) session->top_p = p;
}

void decode_set_max_tokens(DecodeSession* session, uint32_t max_tokens) {
    if (session && max_tokens > 0) session->max_new_tokens = max_tokens;
}

/* ========================================================================
 * 6. INFERENCE
 * ======================================================================== */

RocStatus decode_generate(DecodeSession* session,
                           const uint32_t* prompt_tokens,
                           uint32_t prompt_length,
                           uint32_t* out_tokens,
                           uint32_t* out_length) {
    if (!session || !prompt_tokens || !out_tokens || !out_length) {
        return ROC_ERROR_INVALID_IR;
    }

    const ModelConfig* cfg = &session->model;

    /* Validate prompt */
    if (prompt_length >= cfg->max_seq_length) {
        fprintf(stderr, "Decode: Prompt too long (%u >= %u)\n", 
                prompt_length, cfg->max_seq_length);
        return ROC_ERROR_INVALID_SHAPE;
    }

    /* Clear output buffer */
    gpu_runtime_memset(session->gpu_output_tokens, 0, 
                       cfg->max_seq_length * sizeof(uint32_t), session->hip_stream);

    /* Copy prompt to GPU output buffer (kernel will read initial token from here) */
    gpu_runtime_memcpy_h2d(session->gpu_output_tokens, prompt_tokens,
                           prompt_length * sizeof(uint32_t), session->hip_stream);

    /* Clear KV cache */
    size_t kv_cache_size = (size_t)cfg->num_layers * cfg->max_seq_length 
                          * cfg->num_kv_heads * cfg->head_dim 
                          * dtype_size(cfg->compute_dtype);
    gpu_runtime_memset(session->gpu_kv_cache_k, 0, kv_cache_size, session->hip_stream);
    gpu_runtime_memset(session->gpu_kv_cache_v, 0, kv_cache_size, session->hip_stream);

    /* Synchronize before kernel launch */
    gpu_runtime_stream_synchronize(session->hip_stream);

    /* Launch persistent decode kernel */
    uint32_t initial_token = prompt_tokens[prompt_length - 1];

    LaunchConfig launch = {
        .grid_dim_x = 1,
        .grid_dim_y = 1,
        .grid_dim_z = 1,
        .block_dim_x = 64,  /* One wavefront */
        .block_dim_y = 1,
        .block_dim_z = 1,
        .shared_mem_bytes = 64 * 1024,
        .hip_stream = session->hip_stream
    };

    /* Calculate shared memory requirement */
    size_t shared_mem_needed = 
        cfg->hidden_dim * sizeof(float) +           /* hidden_states */
        cfg->hidden_dim * sizeof(float) +           /* residual */
        cfg->num_heads * cfg->head_dim * sizeof(float) +   /* Q */
        cfg->num_heads * cfg->head_dim * sizeof(float) +   /* K */
        cfg->num_heads * cfg->head_dim * sizeof(float) +   /* V */
        cfg->num_heads * cfg->head_dim * sizeof(float) +   /* attn_out */
        cfg->intermediate_dim * sizeof(float) +     /* FFN intermediate */
        cfg->vocab_size * sizeof(float);            /* logits */

    launch.shared_mem_bytes = (uint32_t)shared_mem_needed;

    /* Launch the kernel via runtime */
    RocStatus status = gpu_runtime_launch_decode(
        session->gpu_embed_table,
        session->gpu_lm_head,
        session->gpu_norm_final,
        (const void**)session->gpu_layer_weights,
        session->gpu_kv_cache_k,
        session->gpu_kv_cache_v,
        session->gpu_output_tokens,
        session->gpu_output_length,
        initial_token,
        session->eos_token_id,
        session->max_new_tokens,
        session->temperature,
        session->top_k,
        session->top_p,
        cfg->vocab_size,
        cfg->hidden_dim,
        cfg->num_heads,
        cfg->num_layers,
        cfg->intermediate_dim,
        cfg->max_seq_length,
        cfg->use_gated_ffn,
        &launch
    );

    if (status != ROC_OK) {
        fprintf(stderr, "Decode: Kernel launch failed\n");
        return status;
    }

    /* Synchronize after generation */
    gpu_runtime_stream_synchronize(session->hip_stream);

    /* Copy results back to host */
    gpu_runtime_memcpy_d2h(session->host_output_tokens, session->gpu_output_tokens,
                           cfg->max_seq_length * sizeof(uint32_t), session->hip_stream);
    gpu_runtime_memcpy_d2h(session->host_output_length, session->gpu_output_length,
                           sizeof(uint32_t), session->hip_stream);
    gpu_runtime_stream_synchronize(session->hip_stream);

    /* Copy to user buffer */
    uint32_t generated = *session->host_output_length;
    uint32_t total_tokens = prompt_length + generated;
    if (total_tokens > cfg->max_seq_length) {
        total_tokens = cfg->max_seq_length;
    }

    memcpy(out_tokens, session->host_output_tokens, total_tokens * sizeof(uint32_t));
    *out_length = total_tokens;

    return ROC_OK;
}

RocStatus decode_generate_batch(DecodeSession* session,
                                 const uint32_t** prompt_tokens,
                                 const uint32_t* prompt_lengths,
                                 uint32_t batch_size,
                                 uint32_t** out_tokens,
                                 uint32_t* out_lengths) {
    if (!session || !prompt_tokens || !prompt_lengths || !out_tokens || !out_lengths) {
        return ROC_ERROR_INVALID_IR;
    }

    /* For now, sequential batch processing */
    /* In production: launch multiple blocks, one per sequence */
    for (uint32_t i = 0; i < batch_size; i++) {
        RocStatus status = decode_generate(session, prompt_tokens[i], 
                                           prompt_lengths[i],
                                           out_tokens[i], &out_lengths[i]);
        if (status != ROC_OK) {
            return status;
        }
    }

    return ROC_OK;
}

/* ========================================================================
 * 7. UTILITY
 * ======================================================================== */

void decode_session_info(const DecodeSession* session, FILE* out) {
    if (!session || !out) return;

    const ModelConfig* cfg = &session->model;

    fprintf(out, "\n");
    fprintf(out, "╔══════════════════════════════════════════════════════════════════════╗\n");
    fprintf(out, "║              DECODE SESSION INFORMATION                               ║\n");
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");
    fprintf(out, "║ Model Architecture: %-48s ║\n",
            cfg->arch == MODEL_ARCH_LLAMA ? "LLaMA" :
            cfg->arch == MODEL_ARCH_LLAMA3 ? "LLaMA3" :
            cfg->arch == MODEL_ARCH_MISTRAL ? "Mistral" :
            cfg->arch == MODEL_ARCH_MIXTRAL ? "Mixtral" :
            cfg->arch == MODEL_ARCH_GEMMA ? "Gemma" :
            cfg->arch == MODEL_ARCH_QWEN ? "Qwen" : "Custom");
    fprintf(out, "║ Vocab Size: %-8d    Hidden Dim: %-6d    Layers: %-4d          ║\n",
            cfg->vocab_size, cfg->hidden_dim, cfg->num_layers);
    fprintf(out, "║ Heads: %-4d             KV Heads: %-4d      Head Dim: %-4d         ║\n",
            cfg->num_heads, cfg->num_kv_heads, cfg->head_dim);
    fprintf(out, "║ Max Seq Length: %-6d  Intermediate: %-6d  RoPE Theta: %-8d   ║\n",
            cfg->max_seq_length, cfg->intermediate_dim, cfg->rope_theta);
    fprintf(out, "║ Weight DType: %-4s      Compute DType: %-4s                       ║\n",
            cfg->weight_dtype == DTYPE_FP32 ? "FP32" :
            cfg->weight_dtype == DTYPE_FP16 ? "FP16" : "BF16",
            cfg->compute_dtype == DTYPE_FP32 ? "FP32" :
            cfg->compute_dtype == DTYPE_FP16 ? "FP16" : "BF16");
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");
    fprintf(out, "║ DECODE PARAMETERS                                                    ║\n");
    fprintf(out, "║   Temperature: %.3f    Top-k: %-4d    Top-p: %.3f                 ║\n",
            session->temperature, session->top_k, session->top_p);
    fprintf(out, "║   Max New Tokens: %-4d  EOS Token: %-4d                           ║\n",
            session->max_new_tokens, session->eos_token_id);
    fprintf(out, "╠══════════════════════════════════════════════════════════════════════╣\n");
    fprintf(out, "║ GPU RESOURCES                                                        ║\n");
    fprintf(out, "║   Device ID: %-3d                                                     ║\n",
            session->gpu_device_id);
    fprintf(out, "║   KV Cache K: %p                                                     ║\n",
            session->gpu_kv_cache_k);
    fprintf(out, "║   KV Cache V: %p                                                     ║\n",
            session->gpu_kv_cache_v);
    fprintf(out, "║   Use Flash Attention: %-3s                                          ║\n",
            session->use_flash_attention ? "Yes" : "No");
    fprintf(out, "╚══════════════════════════════════════════════════════════════════════╝\n");
    fprintf(out, "\n");

    /* Dump IR program */
    if (session->ir_program) {
        ir_program_dump(session->ir_program, out);
    }
}
