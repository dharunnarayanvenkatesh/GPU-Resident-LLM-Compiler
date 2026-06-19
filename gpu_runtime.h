/**
 * gpu_runtime.h
 * 
 * ROCm/HIP Runtime Wrapper.
 * 
 * Abstracts HIP API calls to provide:
 *   - Device initialization and management
 *   - GPU memory allocation (with alignment for AMD coalescing)
 *   - Stream creation and synchronization
 *   - Kernel launch for persistent decode
 *   - Memory copy (H2D, D2D, D2H)
 * 
 * All HIP-specific code is contained here for easy porting.
 */

#ifndef GPU_RUNTIME_H
#define GPU_RUNTIME_H

#include "unified_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================
 * 1. DEVICE MANAGEMENT
 * ======================================================================== */

/* Initialize GPU runtime on specified device */
RocStatus gpu_runtime_init(int device_id);

/* Shutdown GPU runtime */
void gpu_runtime_shutdown(void);

/* Get number of available AMD GPUs */
int gpu_runtime_get_device_count(void);

/* Get device properties */
RocStatus gpu_runtime_get_device_props(int device_id, char* name, size_t name_len,
                                        int* compute_units, size_t* vram_bytes);

/* ========================================================================
 * 2. MEMORY MANAGEMENT
 * ======================================================================== */

/* Allocate GPU memory (device-visible, host-inaccessible) */
void* gpu_runtime_alloc(size_t size);

/* Free GPU memory */
void gpu_runtime_free(void* ptr);

/* Allocate pinned host memory for fast H2D/D2H transfers */
void* gpu_runtime_alloc_pinned(size_t size);
void gpu_runtime_free_pinned(void* ptr);

/* Set GPU memory to a value */
void gpu_runtime_memset(void* ptr, int value, size_t size, void* stream);

/* ========================================================================
 * 3. STREAM MANAGEMENT
 * ======================================================================== */

/* Create an async execution stream */
void* gpu_runtime_create_stream(void);

/* Destroy stream */
void gpu_runtime_destroy_stream(void* stream);

/* Synchronize stream (block until all operations complete) */
void gpu_runtime_stream_synchronize(void* stream);

/* ========================================================================
 * 4. MEMORY COPY
 * ======================================================================== */

/* Host to Device */
void gpu_runtime_memcpy_h2d(void* dst, const void* src, size_t size, void* stream);

/* Device to Host */
void gpu_runtime_memcpy_d2h(void* dst, const void* src, size_t size, void* stream);

/* Device to Device */
void gpu_runtime_memcpy_d2d(void* dst, const void* src, size_t size, void* stream);

/* ========================================================================
 * 5. KERNEL LAUNCH
 * ======================================================================== */

/* 
 * Launch the persistent decode kernel.
 * This is the primary interface for inference execution.
 */
RocStatus gpu_runtime_launch_decode(
    const void* embed_table,
    const void* lm_head_weight,
    const void* norm_final_weight,
    const void** layer_weights,     /* Array of weight pointers */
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
    const LaunchConfig* config);

/* Launch FlashAttention kernel */
RocStatus gpu_runtime_launch_flash_attn(
    const void* Q, const void* K, const void* V, void* O,
    uint32_t batch_size, uint32_t num_heads, uint32_t seq_len, uint32_t head_dim,
    const LaunchConfig* config);

/* ========================================================================
 * 6. EVENTS & TIMING
 * ======================================================================== */

/* Create event for timing */
void* gpu_runtime_create_event(void);
void gpu_runtime_destroy_event(void* event);
void gpu_runtime_record_event(void* event, void* stream);
float gpu_runtime_event_elapsed_ms(void* start, void* end);

/* ========================================================================
 * 7. UTILITIES
 * ======================================================================== */

/* Check for HIP errors and print message */
void gpu_runtime_check_error(const char* operation);

/* Get last error string */
const char* gpu_runtime_get_error_string(void);

/* Synchronize entire device */
void gpu_runtime_device_synchronize(void);

#ifdef __cplusplus
}
#endif

#endif /* GPU_RUNTIME_H */
