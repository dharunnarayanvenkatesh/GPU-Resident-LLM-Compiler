/**
 * gpu_runtime.c
 * 
 * ROCm/HIP Runtime Wrapper Implementation.
 * 
 * This file contains all direct HIP API calls. To port to a different
 * GPU backend, only this file needs modification.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>

#include "gpu_runtime.h"

/* ========================================================================
 * 1. INTERNAL STATE
 * ======================================================================== */

static int g_current_device = -1;
static hipStream_t g_default_stream = 0;

/* ========================================================================
 * 2. ERROR HANDLING
 * ======================================================================== */

static const char* hip_error_string(hipError_t err) {
    return hipGetErrorString(err);
}

void gpu_runtime_check_error(const char* operation) {
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP Error in '%s': %s\n", operation, hip_error_string(err));
    }
}

const char* gpu_runtime_get_error_string(void) {
    return hipGetErrorString(hipGetLastError());
}

/* ========================================================================
 * 3. DEVICE MANAGEMENT
 * ======================================================================== */

RocStatus gpu_runtime_init(int device_id) {
    hipError_t err = hipInit(0);
    if (err != hipSuccess) {
        fprintf(stderr, "HIP Init failed: %s\n", hip_error_string(err));
        return ROC_ERROR_RUNTIME;
    }

    int device_count = gpu_runtime_get_device_count();
    if (device_count == 0) {
        fprintf(stderr, "No AMD GPUs found\n");
        return ROC_ERROR_RUNTIME;
    }

    if (device_id < 0 || device_id >= device_count) {
        device_id = 0;
    }

    err = hipSetDevice(device_id);
    if (err != hipSuccess) {
        fprintf(stderr, "HIP SetDevice failed: %s\n", hip_error_string(err));
        return ROC_ERROR_RUNTIME;
    }

    g_current_device = device_id;

    /* Print device info */
    hipDeviceProp_t props;
    hipGetDeviceProperties(&props, device_id);
    printf("[GPU Runtime] Device %d: %s\n", device_id, props.name);
    printf("[GPU Runtime]   Compute Units: %d\n", props.multiProcessorCount);
    printf("[GPU Runtime]   VRAM: %.1f GB\n", props.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("[GPU Runtime]   Wavefront Size: %d\n", props.warpSize);
    printf("[GPU Runtime]   Max Threads/Block: %d\n", props.maxThreadsPerBlock);
    printf("[GPU Runtime]   L2 Cache: %d KB\n", props.l2CacheSize / 1024);
    printf("[GPU Runtime]   GCN Arch: %d\n", props.major);

    return ROC_OK;
}

void gpu_runtime_shutdown(void) {
    if (g_default_stream != 0) {
        hipStreamDestroy(g_default_stream);
        g_default_stream = 0;
    }
    hipDeviceReset();
    g_current_device = -1;
}

int gpu_runtime_get_device_count(void) {
    int count = 0;
    hipGetDeviceCount(&count);
    return count;
}

RocStatus gpu_runtime_get_device_props(int device_id, char* name, size_t name_len,
                                        int* compute_units, size_t* vram_bytes) {
    hipDeviceProp_t props;
    hipError_t err = hipGetDeviceProperties(&props, device_id);
    if (err != hipSuccess) {
        return ROC_ERROR_RUNTIME;
    }

    if (name && name_len > 0) {
        strncpy(name, props.name, name_len - 1);
        name[name_len - 1] = '\0';
    }
    if (compute_units) *compute_units = props.multiProcessorCount;
    if (vram_bytes) *vram_bytes = props.totalGlobalMem;

    return ROC_OK;
}

/* ========================================================================
 * 4. MEMORY MANAGEMENT
 * ======================================================================== */

void* gpu_runtime_alloc(size_t size) {
    if (size == 0) return NULL;

    void* ptr = NULL;
    /* Use hipMalloc for device memory */
    hipError_t err = hipMalloc(&ptr, size);
    if (err != hipSuccess) {
        fprintf(stderr, "hipMalloc(%zu) failed: %s\n", size, hip_error_string(err));
        return NULL;
    }
    return ptr;
}

void gpu_runtime_free(void* ptr) {
    if (ptr) {
        hipFree(ptr);
    }
}

void* gpu_runtime_alloc_pinned(size_t size) {
    void* ptr = NULL;
    hipError_t err = hipHostMalloc(&ptr, size, hipHostMallocDefault);
    if (err != hipSuccess) {
        fprintf(stderr, "hipHostMalloc(%zu) failed: %s\n", size, hip_error_string(err));
        return NULL;
    }
    return ptr;
}

void gpu_runtime_free_pinned(void* ptr) {
    if (ptr) {
        hipHostFree(ptr);
    }
}

void gpu_runtime_memset(void* ptr, int value, size_t size, void* stream) {
    hipStream_t s = stream ? (hipStream_t)stream : 0;
    hipMemsetAsync(ptr, value, size, s);
}

/* ========================================================================
 * 5. STREAM MANAGEMENT
 * ======================================================================== */

void* gpu_runtime_create_stream(void) {
    hipStream_t stream;
    hipError_t err = hipStreamCreate(&stream);
    if (err != hipSuccess) {
        fprintf(stderr, "hipStreamCreate failed: %s\n", hip_error_string(err));
        return NULL;
    }
    return (void*)stream;
}

void gpu_runtime_destroy_stream(void* stream) {
    if (stream) {
        hipStreamDestroy((hipStream_t)stream);
    }
}

void gpu_runtime_stream_synchronize(void* stream) {
    hipStream_t s = stream ? (hipStream_t)stream : 0;
    hipStreamSynchronize(s);
}

/* ========================================================================
 * 6. MEMORY COPY
 * ======================================================================== */

void gpu_runtime_memcpy_h2d(void* dst, const void* src, size_t size, void* stream) {
    hipStream_t s = stream ? (hipStream_t)stream : 0;
    hipMemcpyAsync(dst, src, size, hipMemcpyHostToDevice, s);
}

void gpu_runtime_memcpy_d2h(void* dst, const void* src, size_t size, void* stream) {
    hipStream_t s = stream ? (hipStream_t)stream : 0;
    hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToHost, s);
}

void gpu_runtime_memcpy_d2d(void* dst, const void* src, size_t size, void* stream) {
    hipStream_t s = stream ? (hipStream_t)stream : 0;
    hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToDevice, s);
}

/* ========================================================================
 * 7. KERNEL LAUNCH
 * ======================================================================== */

/* Forward declarations of kernels from gpu_interpreter.hip */
extern "C" {
    void persistent_decode_kernel(
        const float* embed_table,
        const float* lm_head_weight,
        const float* norm_final_weight,
        const float** layer_w_q,
        const float** layer_w_k,
        const float** layer_w_v,
        const float** layer_w_o,
        const float** layer_w_gate,
        const float** layer_w_up,
        const float** layer_w_down,
        const float** layer_norm1_weight,
        const float** layer_norm2_weight,
        float* kv_cache_k,
        float* kv_cache_v,
        uint32_t* output_tokens,
        uint32_t* output_length,
        uint32_t initial_token,
        uint32_t eos_token_id,
        uint32_t max_new_tokens,
        float temperature,
        uint32_t top_k,
        float top_p,
        uint32_t vocab_size,
        uint32_t hidden_dim,
        uint32_t num_heads,
        uint32_t num_layers,
        uint32_t intermediate_dim,
        uint32_t max_seq_len,
        bool use_gated_ffn);

    void flash_attention_fwd_kernel(
        const float* Q, const float* K, const float* V, float* O,
        uint32_t batch_size, uint32_t num_heads, uint32_t seq_len, 
        uint32_t head_dim, float scale);
}

RocStatus gpu_runtime_launch_decode(
    const void* embed_table,
    const void* lm_head_weight,
    const void* norm_final_weight,
    const void** layer_weights,
    void* kv_cache_k,
    void* kv_cache_v,
    void* output_tokens,
    void* output_length,
    uint32_t initial_token,
    uint32_t eos_token_id,
    uint32_t max_new_tokens,
    float temperature,
    uint32_t top_k,
    float top_p,
    uint32_t vocab_size,
    uint32_t hidden_dim,
    uint32_t num_heads,
    uint32_t num_layers,
    uint32_t intermediate_dim,
    uint32_t max_seq_len,
    bool use_gated_ffn,
    const LaunchConfig* config) {

    if (!config) return ROC_ERROR_INVALID_IR;

    /* Extract layer weight pointers from flat array */
    /* layer_weights is [num_layers * 8] pointers */
    const float** w_q_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** w_k_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** w_v_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** w_o_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** w_gate_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** w_up_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** w_down_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** norm1_arr = (const float**)malloc(num_layers * sizeof(float*));
    const float** norm2_arr = (const float**)malloc(num_layers * sizeof(float*));

    if (!w_q_arr) return ROC_ERROR_OUT_OF_MEMORY;

    for (uint32_t i = 0; i < num_layers; i++) {
        uint32_t base = i * 8;
        w_q_arr[i] = (const float*)layer_weights[base + 0];
        w_k_arr[i] = (const float*)layer_weights[base + 1];
        w_v_arr[i] = (const float*)layer_weights[base + 2];
        w_o_arr[i] = (const float*)layer_weights[base + 3];
        w_gate_arr[i] = (const float*)layer_weights[base + 4];
        w_up_arr[i] = (const float*)layer_weights[base + 5];
        w_down_arr[i] = (const float*)layer_weights[base + 6];
        norm1_arr[i] = (const float*)layer_weights[base + 7];
        /* norm2 stored separately in a real implementation */
        norm2_arr[i] = norm1_arr[i];  /* Placeholder */
    }

    /* Allocate device arrays for layer weight pointers */
    const float** d_w_q = NULL, **d_w_k = NULL, **d_w_v = NULL, **d_w_o = NULL;
    const float** d_w_gate = NULL, **d_w_up = NULL, **d_w_down = NULL;
    const float** d_norm1 = NULL, **d_norm2 = NULL;

    size_t ptr_array_size = num_layers * sizeof(float*);

    hipMalloc(&d_w_q, ptr_array_size);
    hipMalloc(&d_w_k, ptr_array_size);
    hipMalloc(&d_w_v, ptr_array_size);
    hipMalloc(&d_w_o, ptr_array_size);
    hipMalloc(&d_w_gate, ptr_array_size);
    hipMalloc(&d_w_up, ptr_array_size);
    hipMalloc(&d_w_down, ptr_array_size);
    hipMalloc(&d_norm1, ptr_array_size);
    hipMalloc(&d_norm2, ptr_array_size);

    hipStream_t stream = config->hip_stream ? (hipStream_t)config->hip_stream : 0;

    hipMemcpyAsync(d_w_q, w_q_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_w_k, w_k_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_w_v, w_v_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_w_o, w_o_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_w_gate, w_gate_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_w_up, w_up_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_w_down, w_down_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_norm1, norm1_arr, ptr_array_size, hipMemcpyHostToDevice, stream);
    hipMemcpyAsync(d_norm2, norm2_arr, ptr_array_size, hipMemcpyHostToDevice, stream);

    /* Launch configuration */
    dim3 grid(config->grid_dim_x, config->grid_dim_y, config->grid_dim_z);
    dim3 block(config->block_dim_x, config->block_dim_y, config->block_dim_z);

    /* Launch persistent decode kernel */
    hipLaunchKernelGGL(
        persistent_decode_kernel,
        grid, block, config->shared_mem_bytes, stream,
        (const float*)embed_table,
        (const float*)lm_head_weight,
        (const float*)norm_final_weight,
        d_w_q, d_w_k, d_w_v, d_w_o,
        d_w_gate, d_w_up, d_w_down,
        d_norm1, d_norm2,
        (float*)kv_cache_k,
        (float*)kv_cache_v,
        (uint32_t*)output_tokens,
        (uint32_t*)output_length,
        initial_token,
        eos_token_id,
        max_new_tokens,
        temperature,
        top_k,
        top_p,
        vocab_size,
        hidden_dim,
        num_heads,
        num_layers,
        intermediate_dim,
        max_seq_len,
        use_gated_ffn
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n", hipGetErrorString(err));

        /* Cleanup */
        hipFree(d_w_q); hipFree(d_w_k); hipFree(d_w_v); hipFree(d_w_o);
        hipFree(d_w_gate); hipFree(d_w_up); hipFree(d_w_down);
        hipFree(d_norm1); hipFree(d_norm2);
        free(w_q_arr); free(w_k_arr); free(w_v_arr); free(w_o_arr);
        free(w_gate_arr); free(w_up_arr); free(w_down_arr);
        free(norm1_arr); free(norm2_arr);

        return ROC_ERROR_KERNEL_FAIL;
    }

    /* Cleanup temporary arrays */
    hipFree(d_w_q); hipFree(d_w_k); hipFree(d_w_v); hipFree(d_w_o);
    hipFree(d_w_gate); hipFree(d_w_up); hipFree(d_w_down);
    hipFree(d_norm1); hipFree(d_norm2);
    free(w_q_arr); free(w_k_arr); free(w_v_arr); free(w_o_arr);
    free(w_gate_arr); free(w_up_arr); free(w_down_arr);
    free(norm1_arr); free(norm2_arr);

    return ROC_OK;
}

RocStatus gpu_runtime_launch_flash_attn(
    const void* Q, const void* K, const void* V, void* O,
    uint32_t batch_size, uint32_t num_heads, uint32_t seq_len, uint32_t head_dim,
    const LaunchConfig* config) {

    if (!config) return ROC_ERROR_INVALID_IR;

    dim3 grid(batch_size * num_heads, (seq_len + 63) / 64);
    dim3 block(256);

    float scale = 1.0f / sqrtf((float)head_dim);

    hipStream_t stream = config->hip_stream ? (hipStream_t)config->hip_stream : 0;

    hipLaunchKernelGGL(
        flash_attention_fwd_kernel,
        grid, block, 0, stream,
        (const float*)Q, (const float*)K, (const float*)V, (float*)O,
        batch_size, num_heads, seq_len, head_dim, scale
    );

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "FlashAttention launch failed: %s\n", hipGetErrorString(err));
        return ROC_ERROR_KERNEL_FAIL;
    }

    return ROC_OK;
}

/* ========================================================================
 * 8. EVENTS & TIMING
 * ======================================================================== */

void* gpu_runtime_create_event(void) {
    hipEvent_t event;
    hipError_t err = hipEventCreate(&event);
    if (err != hipSuccess) {
        fprintf(stderr, "hipEventCreate failed: %s\n", hip_error_string(err));
        return NULL;
    }
    return (void*)event;
}

void gpu_runtime_destroy_event(void* event) {
    if (event) {
        hipEventDestroy((hipEvent_t)event);
    }
}

void gpu_runtime_record_event(void* event, void* stream) {
    hipEventRecord((hipEvent_t)event, (hipStream_t)stream);
}

float gpu_runtime_event_elapsed_ms(void* start, void* end) {
    float ms = 0.0f;
    hipEventElapsedTime(&ms, (hipEvent_t)start, (hipEvent_t)end);
    return ms;
}

/* ========================================================================
 * 9. UTILITIES
 * ======================================================================== */

void gpu_runtime_device_synchronize(void) {
    hipDeviceSynchronize();
}
