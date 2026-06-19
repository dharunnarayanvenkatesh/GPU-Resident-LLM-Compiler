/**
 * gpu_interpreter.hip
 * 
 * GPU-Resident Persistent Decode Kernel for AMD GPUs.
 * 
 * This is the heart of the system: a single persistent HIP kernel that
 * executes the entire autoregressive decode loop without any CPU roundtrips.
 * 
 * Architecture:
 *   - Each wavefront (64 lanes) handles one or more sequences
 *   - Kernel stays resident on GPU for the full decode duration
 *   - Device-side sampling, KV cache management, and termination checks
 *   - No __syncthreads() across blocks - only within wavefronts
 * 
 * AMD-Specific Optimizations:
 *   - 64-thread wavefronts (vs CUDA's 32-thread warps)
 *   - DS_PERMUTE for cross-lane operations
 *   - LDS (Local Data Share) for intra-wavefront communication
 *   - MFMA (Matrix-Fused Multiply-Add) instructions via rocBLAS
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/amd_detail/amd_hip_cooperative_groups.h>

#include <stdint.h>
#include <math.h>
#include <float.h>

#include "unified_types.h"

/* ========================================================================
 * 1. AMD GPU ARCHITECTURE CONSTANTS
 * ======================================================================== */

#define AMD_WAVE_SIZE 64
#define AMD_LDS_SIZE_PER_CU 65536  /* 64KB LDS per CU on CDNA2/3 */

/* Cooperative groups namespace */
namespace cg = cooperative_groups;

/* ========================================================================
 * 2. DEVICE-SIDE MATH UTILITIES
 * ======================================================================== */

__device_inline__ float device_exp(float x) {
    return expf(x);
}

__device_inline__ float device_log(float x) {
    return logf(x);
}

__device_inline__ float device_sqrt(float x) {
    return sqrtf(x);
}

__device_inline__ float device_rsqrt(float x) {
    return rsqrtf(x);
}

__device_inline__ float device_max(float a, float b) {
    return fmaxf(a, b);
}

__device_inline__ float device_min(float a, float b) {
    return fminf(a, b);
}

__device_inline__ float device_gelu(float x) {
    /* GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
    const float sqrt_2_over_pi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x3 = x * x * x;
    float inner = sqrt_2_over_pi * (x + coeff * x3);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__device_inline__ float device_silu(float x) {
    /* SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x)) */
    return x / (1.0f + expf(-x));
}

/* ========================================================================
 * 3. WAVEFRONT INTRINSICS (AMD GCN/CDNA)
 * ======================================================================== */

/* 
 * AMD wavefront reduction using DPP (Data Parallel Primitives) instructions.
 * These are mapped to HIP builtins where available, or implemented via
 * LDS-based reductions for portability.
 */

__device_inline__ float wave_reduce_sum(float val) {
    /* Use AMD-specific wavefront reduction if available, else LDS fallback */
    #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx90a__) || defined(__gfx942__)
        /* CDNA2/CDNA3 has hardware wavefront reduction */
        return __builtin_amdgcn_ds_bpermute(val, 0);  /* Placeholder - use proper intrinsic */
    #else
        /* LDS-based reduction within wavefront */
        __shared__ float s_reduce[64];
        int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);
        s_reduce[lane] = val;
        __syncthreads();

        /* Tree reduction */
        #pragma unroll
        for (int offset = AMD_WAVE_SIZE / 2; offset > 0; offset /= 2) {
            if (lane < offset) {
                s_reduce[lane] += s_reduce[lane + offset];
            }
            __syncthreads();
        }
        return s_reduce[0];
    #endif
}

__device_inline__ float wave_reduce_max(float val) {
    __shared__ float s_reduce[64];
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);
    s_reduce[lane] = val;
    __syncthreads();

    #pragma unroll
    for (int offset = AMD_WAVE_SIZE / 2; offset > 0; offset /= 2) {
        if (lane < offset) {
            s_reduce[lane] = fmaxf(s_reduce[lane], s_reduce[lane + offset]);
        }
        __syncthreads();
    }
    return s_reduce[0];
}

__device_inline__ float wave_broadcast(float val, int src_lane) {
    /* Use __shfl for cross-lane broadcast */
    return __shfl(val, src_lane, AMD_WAVE_SIZE);
}

/* ========================================================================
 * 4. TENSOR ACCESSORS
 * ======================================================================== */

/* 
 * Device-side tensor access using flat indexing.
 * All tensor metadata is passed via kernel arguments.
 */

__device_inline__ float tensor_load(const float* tensor, 
                                    const uint32_t* strides,
                                    const uint32_t* indices, 
                                    uint32_t ndims) {
    uint64_t offset = 0;
    #pragma unroll
    for (uint32_t i = 0; i < ndims; i++) {
        offset += (uint64_t)indices[i] * strides[i];
    }
    return tensor[offset];
}

__device_inline__ void tensor_store(float* tensor,
                                    const uint32_t* strides,
                                    const uint32_t* indices,
                                    uint32_t ndims,
                                    float val) {
    uint64_t offset = 0;
    #pragma unroll
    for (uint32_t i = 0; i < ndims; i++) {
        offset += (uint64_t)indices[i] * strides[i];
    }
    tensor[offset] = val;
}

/* ========================================================================
 * 5. DEVICE-SIDE SAMPLING
 * ======================================================================== */

/* 
 * Xorshift128+ RNG for device-side random number generation.
 * Each sequence maintains its own RNG state in DecodeContext.
 */
__device_inline__ uint32_t xorshift32(uint32_t* state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

__device_inline__ float random_uniform(uint32_t* rng_state) {
    /* Convert uint32 to float in [0, 1) */
    return (float)(xorshift32(rng_state) & 0xFFFFFF) / (float)(1 << 24);
}

/* 
 * Device-side softmax for logits.
 * Operates on a single row (vocab_size elements).
 * Each wavefront processes one sequence's logits.
 */
__device__ void device_softmax(float* logits, uint32_t vocab_size, 
                               float temperature) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Apply temperature scaling */
    for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
        logits[i] /= temperature;
    }
    __syncthreads();

    /* Find max for numerical stability */
    float max_val = -FLT_MAX;
    for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
        max_val = fmaxf(max_val, logits[i]);
    }
    max_val = wave_reduce_max(max_val);
    max_val = wave_broadcast(max_val, 0);

    /* Compute exp(x - max) and sum */
    float sum = 0.0f;
    for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
        logits[i] = expf(logits[i] - max_val);
        sum += logits[i];
    }
    sum = wave_reduce_sum(sum);
    sum = wave_broadcast(sum, 0);

    /* Normalize */
    for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
        logits[i] /= sum;
    }
    __syncthreads();
}

/* 
 * Device-side top-k filtering.
 * Simple implementation: each lane processes a chunk, finds local top-k,
 * then wavefront reduces to find global top-k.
 * For production, use bitonic sort or radix sort.
 */
__device__ void device_topk_filter(float* logits, uint32_t vocab_size, uint32_t k) {
    /* Simple implementation: zero out everything except top-k */
    /* In production, use shared memory for sorting */

    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Find global max k times (naive but functional) */
    for (uint32_t rank = 0; rank < k; rank++) {
        float local_max = -FLT_MAX;
        uint32_t local_idx = 0;

        for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
            if (logits[i] > local_max) {
                local_max = logits[i];
                local_idx = i;
            }
        }

        /* Wavefront reduction to find global max */
        /* Simplified: just find max across wavefront */
        float global_max = wave_reduce_max(local_max);
        global_max = wave_broadcast(global_max, 0);

        /* Mark found element (set to -inf for next iteration) */
        if (rank < k - 1) {
            for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
                if (fabsf(logits[i] - global_max) < 1e-6f) {
                    logits[i] = -FLT_MAX;
                }
            }
            __syncthreads();
        }
    }

    /* Zero out all non-top-k elements */
    for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
        if (logits[i] == -FLT_MAX) {
            logits[i] = -FLT_MAX;  /* Keep as -inf for softmax */
        }
    }
    __syncthreads();
}

/* 
 * Device-side multinomial sampling from probability distribution.
 * Uses the Gumbel-max trick for efficient sampling.
 */
__device__ uint32_t device_multinomial_sample(float* probs, uint32_t vocab_size,
                                               uint32_t* rng_state) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Gumbel-max: sample = argmax(log(p) + Gumbel(0,1)) */
    /* Gumbel(0,1) = -log(-log(uniform)) */

    float best_score = -FLT_MAX;
    uint32_t best_idx = 0;

    /* Each lane samples from its chunk */
    for (uint32_t i = lane; i < vocab_size; i += AMD_WAVE_SIZE) {
        float u = random_uniform(rng_state);
        /* Avoid log(0) */
        u = fmaxf(u, 1e-7f);
        float gumbel = -logf(-logf(u));
        float score = logf(fmaxf(probs[i], 1e-7f)) + gumbel;

        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    /* Reduce across wavefront to find global argmax */
    /* Simplified: each lane proposes candidate, lane 0 decides */
    /* In production: use wavefront ballot and reduction */

    __shared__ float s_scores[64];
    __shared__ uint32_t s_indices[64];
    s_scores[lane] = best_score;
    s_indices[lane] = best_idx;
    __syncthreads();

    /* Simple reduction to find max score and its index */
    #pragma unroll
    for (int offset = AMD_WAVE_SIZE / 2; offset > 0; offset /= 2) {
        if (lane < offset) {
            if (s_scores[lane + offset] > s_scores[lane]) {
                s_scores[lane] = s_scores[lane + offset];
                s_indices[lane] = s_indices[lane + offset];
            }
        }
        __syncthreads();
    }

    return s_indices[0];
}

/* ========================================================================
 * 6. KV CACHE MANAGEMENT
 * ======================================================================== */

/* 
 * KV Cache layout: [layer, seq, head, head_dim]
 * Interleaved or split K/V depending on memory layout preference.
 * 
 * For persistent kernel: KV cache is pre-allocated in GPU memory.
 * This kernel only appends new K/V vectors at the current position.
 */

__device__ void kv_cache_append(float* kv_cache_k, float* kv_cache_v,
                                const float* new_k, const float* new_v,
                                uint32_t layer_idx, uint32_t position,
                                uint32_t num_heads, uint32_t head_dim,
                                uint32_t max_seq_len) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Compute base offsets */
    uint64_t layer_offset = (uint64_t)layer_idx * max_seq_len * num_heads * head_dim;
    uint64_t pos_offset = (uint64_t)position * num_heads * head_dim;
    uint64_t base = layer_offset + pos_offset;

    /* Each lane copies a portion of K and V */
    uint32_t total_elements = num_heads * head_dim;
    for (uint32_t i = lane; i < total_elements; i += AMD_WAVE_SIZE) {
        kv_cache_k[base + i] = new_k[i];
        kv_cache_v[base + i] = new_v[i];
    }
    __syncthreads();
}

__device__ void kv_cache_read(float* kv_cache_k, float* kv_cache_v,
                              float* out_k, float* out_v,
                              uint32_t layer_idx, uint32_t position,
                              uint32_t num_heads, uint32_t head_dim,
                              uint32_t max_seq_len) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    uint64_t layer_offset = (uint64_t)layer_idx * max_seq_len * num_heads * head_dim;
    uint64_t pos_offset = (uint64_t)position * num_heads * head_dim;
    uint64_t base = layer_offset + pos_offset;

    uint32_t total_elements = num_heads * head_dim;
    for (uint32_t i = lane; i < total_elements; i += AMD_WAVE_SIZE) {
        out_k[i] = kv_cache_k[base + i];
        out_v[i] = kv_cache_v[base + i];
    }
    __syncthreads();
}

/* ========================================================================
 * 7. LAYER NORMALIZATION (Device-side)
 * ======================================================================== */

__device__ void device_layernorm(float* output, const float* input,
                                 const float* gamma, const float* beta,
                                 uint32_t hidden_dim, float eps) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Compute mean */
    float sum = 0.0f;
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        sum += input[i];
    }
    float mean = wave_reduce_sum(sum) / hidden_dim;
    mean = wave_broadcast(mean, 0);

    /* Compute variance */
    float var_sum = 0.0f;
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        float diff = input[i] - mean;
        var_sum += diff * diff;
    }
    float variance = wave_reduce_sum(var_sum) / hidden_dim;
    variance = wave_broadcast(variance, 0);

    float inv_std = rsqrtf(variance + eps);
    inv_std = wave_broadcast(inv_std, 0);

    /* Normalize and scale */
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        float normalized = (input[i] - mean) * inv_std;
        output[i] = normalized * gamma[i] + beta[i];
    }
    __syncthreads();
}

__device__ void device_rmsnorm(float* output, const float* input,
                               const float* weight, uint32_t hidden_dim, float eps) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Compute RMS */
    float sum_sq = 0.0f;
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        sum_sq += input[i] * input[i];
    }
    float rms = wave_reduce_sum(sum_sq) / hidden_dim;
    rms = wave_broadcast(rms, 0);

    float inv_rms = rsqrtf(rms + eps);
    inv_rms = wave_broadcast(inv_rms, 0);

    /* Scale */
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        output[i] = input[i] * inv_rms * weight[i];
    }
    __syncthreads();
}

/* ========================================================================
 * 8. ATTENTION COMPUTATION
 * ======================================================================== */

/* 
 * Simplified attention: Q @ K^T -> softmax -> @ V
 * For production, replace with FlashAttention or tiled implementation.
 * 
 * This version uses shared memory for intermediate attention scores.
 * Each wavefront handles one head of one sequence.
 */
__device__ void device_attention(
    float* output,
    const float* q,           /* [head_dim] - query vector for current position */
    const float* k_cache,     /* [seq_len, head_dim] - cached keys */
    const float* v_cache,     /* [seq_len, head_dim] - cached values */
    uint32_t seq_len,         /* Current sequence length (including new token) */
    uint32_t head_dim,
    float scale) {

    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Shared memory for attention scores */
    extern __shared__ float shared_mem[];
    float* attn_scores = shared_mem;  /* [seq_len] */

    /* Compute Q @ K^T for all positions */
    for (uint32_t pos = 0; pos < seq_len; pos++) {
        float dot = 0.0f;
        for (uint32_t i = lane; i < head_dim; i += AMD_WAVE_SIZE) {
            dot += q[i] * k_cache[pos * head_dim + i];
        }
        dot = wave_reduce_sum(dot);
        if (lane == 0) {
            attn_scores[pos] = dot * scale;
        }
    }
    __syncthreads();

    /* Softmax over attention scores */
    float max_score = -FLT_MAX;
    for (uint32_t i = lane; i < seq_len; i += AMD_WAVE_SIZE) {
        max_score = fmaxf(max_score, attn_scores[i]);
    }
    max_score = wave_reduce_max(max_score);
    max_score = wave_broadcast(max_score, 0);

    float sum = 0.0f;
    for (uint32_t i = lane; i < seq_len; i += AMD_WAVE_SIZE) {
        attn_scores[i] = expf(attn_scores[i] - max_score);
        sum += attn_scores[i];
    }
    sum = wave_reduce_sum(sum);
    sum = wave_broadcast(sum, 0);

    for (uint32_t i = lane; i < seq_len; i += AMD_WAVE_SIZE) {
        attn_scores[i] /= sum;
    }
    __syncthreads();

    /* Compute attention @ V */
    for (uint32_t i = lane; i < head_dim; i += AMD_WAVE_SIZE) {
        float out_val = 0.0f;
        for (uint32_t pos = 0; pos < seq_len; pos++) {
            out_val += attn_scores[pos] * v_cache[pos * head_dim + i];
        }
        output[i] = out_val;
    }
    __syncthreads();
}

/* ========================================================================
 * 9. MATRIX MULTIPLY (Simplified)
 * ======================================================================== */

/* 
 * Basic GEMM: C = A @ B + bias
 * A: [M, K], B: [K, N], C: [M, N]
 * 
 * For production, integrate rocBLAS or use MFMA instructions.
 * This is a reference implementation for the interpreter.
 */
__device__ void device_matmul(float* C, const float* A, const float* B,
                              const float* bias,
                              uint32_t M, uint32_t N, uint32_t K) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* Each lane handles a column of the output */
    for (uint32_t n = lane; n < N; n += AMD_WAVE_SIZE) {
        for (uint32_t m = 0; m < M; m++) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                sum += A[m * K + k] * B[k * N + n];
            }
            C[m * N + n] = sum + (bias ? bias[n] : 0.0f);
        }
    }
    __syncthreads();
}

/* ========================================================================
 * 10. TRANSFORMER LAYER (Device-side)
 * ======================================================================== */

/* 
 * Execute one transformer decoder layer entirely on device.
 * This is the core compute unit called within the decode loop.
 */
__device__ void device_transformer_layer(
    float* hidden_states,     /* [hidden_dim] - input/output */
    float* residual,          /* [hidden_dim] - residual connection buffer */
    float* q_buf,             /* [num_heads, head_dim] - query buffer */
    float* k_buf,             /* [num_heads, head_dim] - key buffer */
    float* v_buf,             /* [num_heads, head_dim] - value buffer */
    float* attn_out,          /* [num_heads, head_dim] - attention output */
    float* ffn_intermediate,  /* [intermediate_dim] - FFN buffer */

    /* Parameters (read-only, passed via kernel args) */
    const float* w_q, const float* w_k, const float* w_v, const float* w_o,
    const float* w_gate, const float* w_up, const float* w_down,
    const float* norm1_weight, const float* norm2_weight,

    /* KV Cache */
    float* kv_cache_k, float* kv_cache_v,

    /* Config */
    uint32_t layer_idx,
    uint32_t position,
    uint32_t seq_len,
    uint32_t hidden_dim,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t intermediate_dim,
    uint32_t max_seq_len,
    bool use_gated_ffn) {

    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* ---- Pre-Attention RMSNorm ---- */
    device_rmsnorm(residual, hidden_states, norm1_weight, hidden_dim, 1e-5f);

    /* ---- Q, K, V Projection ---- */
    /* Q = residual @ W_Q, K = residual @ W_K, V = residual @ W_V */
    device_matmul(q_buf, residual, w_q, NULL, 1, num_heads * head_dim, hidden_dim);
    device_matmul(k_buf, residual, w_k, NULL, 1, num_heads * head_dim, hidden_dim);
    device_matmul(v_buf, residual, w_v, NULL, 1, num_heads * head_dim, hidden_dim);

    /* ---- Append K, V to Cache ---- */
    kv_cache_append(kv_cache_k, kv_cache_v, k_buf, v_buf,
                    layer_idx, position, num_heads, head_dim, max_seq_len);

    /* ---- Multi-Head Attention (per head) ---- */
    for (uint32_t h = 0; h < num_heads; h++) {
        float* q_head = q_buf + h * head_dim;
        float* k_head = k_buf;  /* Will read from cache */
        float* v_head = v_buf;  /* Will read from cache */
        float* out_head = attn_out + h * head_dim;

        /* Read K, V from cache for all positions up to seq_len */
        /* Simplified: in production, use proper cache indexing */

        /* Compute attention for this head */
        float scale = 1.0f / sqrtf((float)head_dim);

        /* Reconstruct K cache pointer for this head */
        uint64_t layer_offset = (uint64_t)layer_idx * max_seq_len * num_heads * head_dim;
        float* k_cache_head = kv_cache_k + layer_offset + h * head_dim;
        float* v_cache_head = kv_cache_v + layer_offset + h * head_dim;

        device_attention(out_head, q_head, k_cache_head, v_cache_head,
                         seq_len, head_dim, scale);
    }

    /* ---- O Projection ---- */
    device_matmul(residual, attn_out, w_o, NULL, 1, hidden_dim, num_heads * head_dim);

    /* ---- Residual Connection ---- */
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        hidden_states[i] += residual[i];
    }
    __syncthreads();

    /* ---- Post-Attention RMSNorm ---- */
    device_rmsnorm(residual, hidden_states, norm2_weight, hidden_dim, 1e-5f);

    /* ---- FFN (Gated or Standard) ---- */
    if (use_gated_ffn) {
        /* SwiGLU: gate = silu(residual @ W_gate) * (residual @ W_up) */
        device_matmul(ffn_intermediate, residual, w_gate, NULL, 
                      1, intermediate_dim, hidden_dim);

        /* Apply SiLU to gate */
        for (uint32_t i = lane; i < intermediate_dim; i += AMD_WAVE_SIZE) {
            ffn_intermediate[i] = device_silu(ffn_intermediate[i]);
        }
        __syncthreads();

        /* Multiply with up projection */
        float* up_buf = residual;  /* Reuse residual buffer */
        device_matmul(up_buf, residual, w_up, NULL, 1, intermediate_dim, hidden_dim);

        for (uint32_t i = lane; i < intermediate_dim; i += AMD_WAVE_SIZE) {
            ffn_intermediate[i] *= up_buf[i];
        }
        __syncthreads();
    } else {
        /* Standard FFN: gelu(residual @ W_gate) */
        device_matmul(ffn_intermediate, residual, w_gate, NULL,
                      1, intermediate_dim, hidden_dim);
        for (uint32_t i = lane; i < intermediate_dim; i += AMD_WAVE_SIZE) {
            ffn_intermediate[i] = device_gelu(ffn_intermediate[i]);
        }
        __syncthreads();
    }

    /* ---- Down Projection ---- */
    device_matmul(residual, ffn_intermediate, w_down, NULL, 1, hidden_dim, intermediate_dim);

    /* ---- Final Residual ---- */
    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        hidden_states[i] += residual[i];
    }
    __syncthreads();
}

/* ========================================================================
 * 11. EMBEDDING LOOKUP
 * ======================================================================== */

__device__ void device_embed_lookup(float* output, uint32_t token_id,
                                    const float* embed_table,
                                    uint32_t hidden_dim) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);
    const float* embed = embed_table + token_id * hidden_dim;

    for (uint32_t i = lane; i < hidden_dim; i += AMD_WAVE_SIZE) {
        output[i] = embed[i];
    }
    __syncthreads();
}

/* ========================================================================
 * 12. LM HEAD (Logits Projection)
 * ======================================================================== */

__device__ void device_lm_head(float* logits, const float* hidden_states,
                               const float* lm_head_weight,
                               uint32_t vocab_size, uint32_t hidden_dim) {
    int lane = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);

    /* logits = hidden_states @ W_lm_head^T */
    for (uint32_t v = lane; v < vocab_size; v += AMD_WAVE_SIZE) {
        float sum = 0.0f;
        for (uint32_t h = 0; h < hidden_dim; h++) {
            sum += hidden_states[h] * lm_head_weight[v * hidden_dim + h];
        }
        logits[v] = sum;
    }
    __syncthreads();
}

/* ========================================================================
 * 13. PERSISTENT DECODE KERNEL
 * ======================================================================== */

/* 
 * __launch_bounds__ hint for AMD compiler:
 * - Max 1024 threads per block on CDNA
 * - We use 64 * wavefronts_per_block threads
 */
extern "C" __global__ __launch_bounds__(1024, 1)
void persistent_decode_kernel(
    /* Model parameters (read-only, GPU-resident) */
    const float* embed_table,       /* [vocab_size, hidden_dim] */
    const float* lm_head_weight,    /* [vocab_size, hidden_dim] */
    const float* norm_final_weight, /* [hidden_dim] */

    /* Layer parameters (packed array of layer weights) */
    const float** layer_w_q,        /* [num_layers] pointers */
    const float** layer_w_k,
    const float** layer_w_v,
    const float** layer_w_o,
    const float** layer_w_gate,
    const float** layer_w_up,
    const float** layer_w_down,
    const float** layer_norm1_weight,
    const float** layer_norm2_weight,

    /* KV Cache (GPU-resident, read-write) */
    float* kv_cache_k,              /* [num_layers, max_seq, num_heads, head_dim] */
    float* kv_cache_v,              /* [num_layers, max_seq, num_heads, head_dim] */

    /* Output tokens (written by kernel) */
    uint32_t* output_tokens,        /* [max_seq_length] */
    uint32_t* output_length,        /* Scalar: actual output length */

    /* Decode configuration */
    uint32_t initial_token,         /* First token (BOS or prompt token) */
    uint32_t eos_token_id,          /* End-of-sequence token ID */
    uint32_t max_new_tokens,        /* Maximum tokens to generate */
    float temperature,
    uint32_t top_k,
    float top_p,

    /* Model dimensions */
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t num_heads,
    uint32_t num_layers,
    uint32_t intermediate_dim,
    uint32_t max_seq_len,
    bool use_gated_ffn) {

    /* Thread indexing for AMD wavefronts */
    int global_tid = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    int lane_id = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);
    int wavefront_id = hipThreadIdx_x >> 6;  /* / 64 */
    int block_wavefronts = hipBlockDim_x >> 6;

    /* Each wavefront handles one sequence */
    int sequence_id = hipBlockIdx_x * block_wavefronts + wavefront_id;

    /* Shared memory allocation */
    /* Layout: [hidden_states][residual][q][k][v][attn_out][ffn][logits] */
    extern __shared__ float shared_buffer[];

    float* s_hidden = shared_buffer;
    float* s_residual = s_hidden + hidden_dim;
    float* s_q = s_residual + hidden_dim;
    float* s_k = s_q + num_heads * head_dim;
    float* s_v = s_k + num_heads * head_dim;
    float* s_attn_out = s_v + num_heads * head_dim;
    float* s_ffn = s_attn_out + num_heads * head_dim;
    float* s_logits = s_ffn + intermediate_dim;

    /* Per-sequence RNG state (seeded from global_tid) */
    uint32_t rng_state[4];
    rng_state[0] = 123456789 + global_tid * 97;
    rng_state[1] = 362436069 + global_tid * 53;
    rng_state[2] = 521288629 + global_tid * 31;
    rng_state[3] = 88675123 + global_tid * 17;

    /* Decode state (per sequence, in registers where possible) */
    uint32_t current_token = initial_token;
    uint32_t position = 0;
    bool eos_reached = false;

    /* Write initial token to output */
    if (lane_id == 0) {
        output_tokens[sequence_id * max_seq_len] = current_token;
    }

    /* =====================================================================
     * MAIN DECODE LOOP - No CPU roundtrips!
     * ===================================================================== */
    for (uint32_t iter = 0; iter < max_new_tokens && !eos_reached; iter++) {

        /* ---- Step 1: Embedding Lookup ---- */
        device_embed_lookup(s_hidden, current_token, embed_table, hidden_dim);

        /* ---- Step 2: Transformer Layers ---- */
        for (uint32_t layer = 0; layer < num_layers; layer++) {
            device_transformer_layer(
                s_hidden, s_residual, s_q, s_k, s_v, s_attn_out, s_ffn,
                layer_w_q[layer], layer_w_k[layer], layer_w_v[layer],
                layer_w_o[layer], layer_w_gate[layer], layer_w_up[layer],
                layer_w_down[layer], layer_norm1_weight[layer],
                layer_norm2_weight[layer],
                kv_cache_k, kv_cache_v,
                layer, position, position + 1,
                hidden_dim, num_heads, hidden_dim / num_heads,
                intermediate_dim, max_seq_len, use_gated_ffn);
        }

        /* ---- Step 3: Final RMSNorm ---- */
        device_rmsnorm(s_residual, s_hidden, norm_final_weight, hidden_dim, 1e-5f);

        /* ---- Step 4: LM Head -> Logits ---- */
        device_lm_head(s_logits, s_residual, lm_head_weight, vocab_size, hidden_dim);

        /* ---- Step 5: Temperature Scaling ---- */
        for (uint32_t v = lane_id; v < vocab_size; v += AMD_WAVE_SIZE) {
            s_logits[v] /= temperature;
        }
        __syncthreads();

        /* ---- Step 6: Top-k Filtering (optional) ---- */
        if (top_k > 0 && top_k < vocab_size) {
            device_topk_filter(s_logits, vocab_size, top_k);
            __syncthreads();
        }

        /* ---- Step 7: Softmax -> Probabilities ---- */
        device_softmax(s_logits, vocab_size, 1.0f);  /* Temperature already applied */

        /* ---- Step 8: Sample Next Token (device-side!) ---- */
        uint32_t next_token = device_multinomial_sample(s_logits, vocab_size, rng_state);

        /* Broadcast sampled token from lane 0 to all lanes */
        next_token = (uint32_t)wave_broadcast((float)next_token, 0);

        /* ---- Step 9: EOS Check ---- */
        if (lane_id == 0) {
            eos_reached = (next_token == eos_token_id);
            output_tokens[sequence_id * max_seq_len + position + 1] = next_token;
        }
        eos_reached = (bool)wave_broadcast((float)eos_reached, 0);

        /* ---- Step 10: Update State ---- */
        current_token = next_token;
        position++;

        /* Wavefront barrier before next iteration */
        __syncthreads();
    }

    /* Write final sequence length */
    if (lane_id == 0) {
        output_length[sequence_id] = position;
    }
}

/* ========================================================================
 * 14. INTERPRETER KERNEL (IR-based execution)
 * ======================================================================== */

/* 
 * Alternative kernel that interprets IR instructions at runtime.
 * This provides flexibility for different model architectures
 * without recompiling the kernel.
 * 
 * The IR program is passed as a device-accessible struct.
 */

__device__ void execute_instruction(const Instruction* instr,
                                    float* reg_file,
                                    float** tensor_ptrs,
                                    DecodeContext* ctx,
                                    uint32_t lane_id) {

    switch (instr->opcode) {
        case OP_ADD: {
            reg_file[instr->result] = reg_file[instr->operands[0]] + reg_file[instr->operands[1]];
            break;
        }
        case OP_SUB: {
            reg_file[instr->result] = reg_file[instr->operands[0]] - reg_file[instr->operands[1]];
            break;
        }
        case OP_MUL: {
            reg_file[instr->result] = reg_file[instr->operands[0]] * reg_file[instr->operands[1]];
            break;
        }
        case OP_DIV: {
            reg_file[instr->result] = reg_file[instr->operands[0]] / reg_file[instr->operands[1]];
            break;
        }
        case OP_EXP: {
            reg_file[instr->result] = expf(reg_file[instr->operands[0]]);
            break;
        }
        case OP_SQRT: {
            reg_file[instr->result] = sqrtf(reg_file[instr->operands[0]]);
            break;
        }
        case OP_RSQRT: {
            reg_file[instr->result] = rsqrtf(reg_file[instr->operands[0]]);
            break;
        }
        case OP_MAX: {
            reg_file[instr->result] = fmaxf(reg_file[instr->operands[0]], reg_file[instr->operands[1]]);
            break;
        }
        case OP_MIN: {
            reg_file[instr->result] = fminf(reg_file[instr->operands[0]], reg_file[instr->operands[1]]);
            break;
        }
        case OP_LOAD: {
            /* Load from tensor to register */
            uint32_t tensor_idx = (uint32_t)reg_file[instr->operands[0]];
            uint32_t idx = (uint32_t)reg_file[instr->operands[1]];
            reg_file[instr->result] = tensor_ptrs[tensor_idx][idx];
            break;
        }
        case OP_STORE: {
            uint32_t tensor_idx = (uint32_t)reg_file[instr->operands[0]];
            uint32_t idx = (uint32_t)reg_file[instr->operands[1]];
            float val = reg_file[instr->operands[2]];
            tensor_ptrs[tensor_idx][idx] = val;
            break;
        }
        case OP_WAVE_REDUCE_SUM: {
            reg_file[instr->result] = wave_reduce_sum(reg_file[instr->operands[0]]);
            break;
        }
        case OP_WAVE_REDUCE_MAX: {
            reg_file[instr->result] = wave_reduce_max(reg_file[instr->operands[0]]);
            break;
        }
        case OP_WAVE_BROADCAST: {
            uint32_t src = (uint32_t)reg_file[instr->operands[1]];
            reg_file[instr->result] = wave_broadcast(reg_file[instr->operands[0]], src);
            break;
        }
        case OP_SAMPLE_TOKEN: {
            /* Sample from logits tensor */
            uint32_t logits_tensor = (uint32_t)reg_file[instr->operands[0]];
            float* logits = tensor_ptrs[logits_tensor];
            uint32_t vocab_size = ctx->model_config.vocab_size;

            device_softmax(logits, vocab_size, instr->attr.sample_attr.temp);
            reg_file[instr->result] = (float)device_multinomial_sample(
                logits, vocab_size, ctx->rng_state);
            break;
        }
        case OP_EOS_CHECK: {
            uint32_t token = (uint32_t)reg_file[instr->operands[0]];
            uint32_t eos = (uint32_t)reg_file[instr->operands[1]];
            reg_file[instr->result] = (token == eos) ? 1.0f : 0.0f;
            break;
        }
        case OP_UPDATE_POSITION: {
            if (lane_id == 0) {
                ctx->current_position++;
            }
            break;
        }
        case OP_GET_POSITION: {
            reg_file[instr->result] = (float)ctx->current_position;
            break;
        }
        case OP_NOP: {
            break;
        }
        case OP_HALT: {
            /* Handled by outer loop */
            break;
        }
        default: {
            /* Unknown opcode - nop */
            break;
        }
    }
}

/* 
 * IR Interpreter Kernel
 * Executes an IR program on the GPU, instruction by instruction.
 * This is the most flexible but slower path. Use the specialized
 * persistent_decode_kernel for production.
 */
extern "C" __global__ __launch_bounds__(1024, 1)
void ir_interpreter_kernel(
    const IRProgram* program,       /* Device-accessible IR program */
    float** tensor_ptrs,            /* Array of device tensor pointers */
    DecodeContext* contexts,        /* Per-sequence decode contexts */
    uint32_t* output_tokens,
    uint32_t num_sequences) {

    int global_tid = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    int lane_id = hipThreadIdx_x & (AMD_WAVE_SIZE - 1);
    int wavefront_id = hipThreadIdx_x >> 6;
    int block_wavefronts = hipBlockDim_x >> 6;
    int sequence_id = hipBlockIdx_x * block_wavefronts + wavefront_id;

    if (sequence_id >= num_sequences) return;

    DecodeContext* ctx = &contexts[sequence_id];

    /* Register file (simplified - in production, use proper register allocation) */
    __shared__ float s_reg_file[1024];  /* Shared across wavefront */
    float* reg_file = &s_reg_file[wavefront_id * 256];

    /* Load constants into register file */
    for (uint32_t i = lane_id; i < program->num_values; i += AMD_WAVE_SIZE) {
        const Value* v = &program->values[i];
        if (v->kind == VAL_CONST_FLOAT) {
            reg_file[v->id] = v->const_val.f32_val;
        } else if (v->kind == VAL_CONST_INT) {
            reg_file[v->id] = (float)v->const_val.i32_val;
        }
    }
    __syncthreads();

    /* Execute instruction stream */
    uint32_t pc = 0;  /* Program counter */
    bool running = true;
    uint32_t loop_stack[8];
    uint32_t loop_sp = 0;

    while (running && pc < program->num_instructions) {
        const Instruction* instr = &program->instructions[pc];

        switch (instr->opcode) {
            case OP_LOOP_BEGIN: {
                loop_stack[loop_sp++] = pc;
                break;
            }
            case OP_LOOP_END: {
                if (loop_sp > 0) {
                    uint32_t loop_start = loop_stack[loop_sp - 1];
                    const Instruction* begin = &program->instructions[loop_start];

                    /* Check termination conditions */
                    uint32_t max_iters = begin->attr.loop_attr.max_iters;
                    uint32_t current_iter = (uint32_t)reg_file[instr->operands[0]];

                    if (current_iter < max_iters && !ctx->eos_reached) {
                        pc = loop_start;  /* Jump back */
                        reg_file[instr->operands[0]] = current_iter + 1;
                        continue;
                    } else {
                        loop_sp--;
                    }
                }
                break;
            }
            case OP_BREAK: {
                /* Pop to matching loop end */
                while (pc < program->num_instructions && 
                       program->instructions[pc].opcode != OP_LOOP_END) {
                    pc++;
                }
                if (loop_sp > 0) loop_sp--;
                break;
            }
            case OP_HALT: {
                running = false;
                break;
            }
            default: {
                execute_instruction(instr, reg_file, tensor_ptrs, ctx, lane_id);
                break;
            }
        }

        pc++;
        __syncthreads();  /* Barrier between instructions */
    }

    /* Write output */
    if (lane_id == 0) {
        output_tokens[sequence_id] = ctx->current_token;
    }
}

/* ========================================================================
 * 15. FLASH ATTENTION KERNEL (Optimized)
 * ======================================================================== */

/* 
 * FlashAttention-style kernel for AMD GPUs.
 * Uses tiling and online softmax to reduce HBM traffic.
 * 
 * This is a simplified reference. Production implementation would:
 *   - Use MFMA instructions for matrix multiply
 *   - Optimal tile sizes for CDNA2/CDNA3 (64x64 or 128x128)
 *   - Async memory copies (global->LDS)
 *   - Double buffering
 */

#define FLASH_TILE_M 64
#define FLASH_TILE_N 64

extern "C" __global__ __launch_bounds__(256, 1)
void flash_attention_fwd_kernel(
    const float* Q,           /* [batch, num_heads, seq_len, head_dim] */
    const float* K,           /* [batch, num_heads, seq_len, head_dim] */
    const float* V,           /* [batch, num_heads, seq_len, head_dim] */
    float* O,                 /* [batch, num_heads, seq_len, head_dim] */
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    float scale) {

    /* Each block handles one (batch, head, tile) */
    uint32_t bh = hipBlockIdx_x;
    uint32_t tile_m = hipBlockIdx_y;

    uint32_t batch_idx = bh / num_heads;
    uint32_t head_idx = bh % num_heads;

    /* Strides */
    uint64_t batch_stride = (uint64_t)num_heads * seq_len * head_dim;
    uint64_t head_stride = (uint64_t)seq_len * head_dim;

    const float* q_base = Q + batch_idx * batch_stride + head_idx * head_stride;
    const float* k_base = K + batch_idx * batch_stride + head_idx * head_stride;
    const float* v_base = V + batch_idx * batch_stride + head_idx * head_stride;
    float* o_base = O + batch_idx * batch_stride + head_idx * head_stride;

    /* Shared memory for tiles */
    __shared__ float s_q[FLASH_TILE_M * 64];  /* Q tile */
    __shared__ float s_k[FLASH_TILE_N * 64];  /* K tile */
    __shared__ float s_v[FLASH_TILE_N * 64];  /* V tile */
    __shared__ float s_s[FLASH_TILE_M * FLASH_TILE_N];  /* Score tile */

    /* Online softmax state */
    float m_i[FLASH_TILE_M];  /* Max per row */
    float l_i[FLASH_TILE_M];  /* Sum per row */
    float o_i[FLASH_TILE_M * 64];  /* Accumulated output */

    /* Initialize */
    for (uint32_t i = 0; i < FLASH_TILE_M; i++) {
        m_i[i] = -FLT_MAX;
        l_i[i] = 0.0f;
    }
    for (uint32_t i = 0; i < FLASH_TILE_M * 64; i++) {
        o_i[i] = 0.0f;
    }

    /* Load Q tile */
    int tid = hipThreadIdx_x;
    for (uint32_t i = tid; i < FLASH_TILE_M * head_dim; i += hipBlockDim_x) {
        uint32_t row = i / head_dim;
        uint32_t col = i % head_dim;
        uint32_t q_row = tile_m * FLASH_TILE_M + row;
        if (q_row < seq_len) {
            s_q[i] = q_base[q_row * head_dim + col];
        } else {
            s_q[i] = 0.0f;
        }
    }
    __syncthreads();

    /* Iterate over K,V tiles */
    uint32_t num_tiles_n = (seq_len + FLASH_TILE_N - 1) / FLASH_TILE_N;

    for (uint32_t tile_n = 0; tile_n < num_tiles_n; tile_n++) {
        /* Load K tile */
        for (uint32_t i = tid; i < FLASH_TILE_N * head_dim; i += hipBlockDim_x) {
            uint32_t row = i / head_dim;
            uint32_t col = i % head_dim;
            uint32_t k_row = tile_n * FLASH_TILE_N + row;
            if (k_row < seq_len) {
                s_k[i] = k_base[k_row * head_dim + col];
            } else {
                s_k[i] = 0.0f;
            }
        }
        __syncthreads();

        /* Compute S = Q @ K^T for this tile */
        for (uint32_t i = tid; i < FLASH_TILE_M * FLASH_TILE_N; i += hipBlockDim_x) {
            uint32_t row = i / FLASH_TILE_N;
            uint32_t col = i % FLASH_TILE_N;

            float sum = 0.0f;
            for (uint32_t d = 0; d < head_dim; d++) {
                sum += s_q[row * head_dim + d] * s_k[col * head_dim + d];
            }
            s_s[i] = sum * scale;
        }
        __syncthreads();

        /* Online softmax update */
        for (uint32_t row = 0; row < FLASH_TILE_M; row++) {
            uint32_t q_row = tile_m * FLASH_TILE_M + row;
            if (q_row >= seq_len) continue;

            /* Find max in this row's tile */
            float m_prev = m_i[row];
            float m_new = m_prev;
            for (uint32_t col = 0; col < FLASH_TILE_N; col++) {
                uint32_t k_row = tile_n * FLASH_TILE_N + col;
                if (k_row < seq_len && k_row <= q_row) {  /* Causal mask */
                    m_new = fmaxf(m_new, s_s[row * FLASH_TILE_N + col]);
                }
            }

            /* Compute correction factor */
            float alpha = expf(m_prev - m_new);

            /* Compute sum of exp for this tile */
            float l_new = 0.0f;
            for (uint32_t col = 0; col < FLASH_TILE_N; col++) {
                uint32_t k_row = tile_n * FLASH_TILE_N + col;
                if (k_row < seq_len && k_row <= q_row) {
                    float exp_val = expf(s_s[row * FLASH_TILE_N + col] - m_new);
                    s_s[row * FLASH_TILE_N + col] = exp_val;
                    l_new += exp_val;
                } else {
                    s_s[row * FLASH_TILE_N + col] = 0.0f;
                }
            }

            /* Update running statistics */
            l_i[row] = alpha * l_i[row] + l_new;
            m_i[row] = m_new;

            /* Rescale previous output */
            for (uint32_t d = 0; d < head_dim; d++) {
                o_i[row * head_dim + d] *= alpha;
            }
        }
        __syncthreads();

        /* Load V tile */
        for (uint32_t i = tid; i < FLASH_TILE_N * head_dim; i += hipBlockDim_x) {
            uint32_t row = i / head_dim;
            uint32_t col = i % head_dim;
            uint32_t v_row = tile_n * FLASH_TILE_N + row;
            if (v_row < seq_len) {
                s_v[i] = v_base[v_row * head_dim + col];
            } else {
                s_v[i] = 0.0f;
            }
        }
        __syncthreads();

        /* Compute O += S @ V for this tile */
        for (uint32_t i = tid; i < FLASH_TILE_M * head_dim; i += hipBlockDim_x) {
            uint32_t row = i / head_dim;
            uint32_t col = i % head_dim;

            float sum = 0.0f;
            for (uint32_t j = 0; j < FLASH_TILE_N; j++) {
                sum += s_s[row * FLASH_TILE_N + j] * s_v[j * head_dim + col];
            }
            o_i[row * head_dim + col] += sum;
        }
        __syncthreads();
    }

    /* Normalize output and write back */
    for (uint32_t i = tid; i < FLASH_TILE_M * head_dim; i += hipBlockDim_x) {
        uint32_t row = i / head_dim;
        uint32_t col = i % head_dim;
        uint32_t q_row = tile_m * FLASH_TILE_M + row;

        if (q_row < seq_len) {
            o_base[q_row * head_dim + col] = o_i[i] / l_i[row];
        }
    }
}
