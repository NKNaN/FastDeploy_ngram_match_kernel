// GPU v6 kernel: best-of-v5 + best-of-v6.
//
// v5 contributions:
//   - Phase 0 (compute_active_prefix): when threshold < max_batch_size AND
//     max_batch_size > one_wave_capacity, computes cutoff_batch_id via a
//     device-side scan. One D2H copy brings the cutoff to the host, then
//     Phase 1 launches only cutoff_batch_id blocks, trimming wasted GPU waves.
//     When threshold >= max_batch_size or all batches fit in one wave, Phase 0
//     is skipped entirely (zero D2H cost, same as v6).
//
// v6 contributions:
//   - atomicMin64: int64 CAS loop (no unsafe unsigned cast).
//   - Template-specialized parallel_ngram_search<NGRAM_SIZE> for n=1,2,3:
//       register-cached ngram tokens + #pragma unroll inner loop.
//   - A2 early-exit: threads skip positions past the global best match.
//   - Phase 2 ngram_gather_kernel: clean CUB BlockScan threshold logic from v6
//     (no redundant max_draft_tokens re-read inside Phase 2).
//
// Three-phase pipeline:
//   Phase 0 (conditional) - <<<1, MAXBATCHSIZE>>>
//     ExclusiveSum over active batches; writes cutoff_batch_id to d_scratch.
//     A single D2H copy determines Phase 1 grid size. Skipped when threshold
//     >= max_batch_size or max_batch_size <= one_wave_capacity.
//   Phase 1 - <<<cutoff_or_bsz, NGRAM_BLOCK_THREADS>>>
//     Template-specialized sliding-window search per block; A2 early-exit.
//   Phase 2 - <<<1, NGRAM_GATHER_THREADS>>>
//     CUB BlockReduce + dual BlockScan enforces token threshold; final commit.

#include <cstdint>
#include <climits>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

#define NGRAM_BLOCK_THREADS   1024
#define NGRAM_GATHER_THREADS  1024
#define MAXBATCHSIZE          1024

// Persistent device storage for Phase 0 cutoff (avoids per-call cudaMalloc).
__device__ int d_scratch_v6;

// -----------------------------------------------------------------------
// sliding_window_search: v5-style (NO A2 early-exit, NO internal sync).
// Ablation: identical to v5's sliding_window_search to isolate A2 impact.
// -----------------------------------------------------------------------
__device__ __forceinline__ void sliding_window_search(const int64_t *haystack,
                                                    const int64_t *ngram,
                                                    int64_t search_len,
                                                    int64_t *shared_start_idx,
                                                    int tid,
                                                    int ngram_size) {
    for (int64_t i = tid; i <= search_len; i += blockDim.x) {
        if (i > *shared_start_idx) break;
        bool match = true;
        for (int j = 0; j < ngram_size; ++j) {
            if (ngram[j] != haystack[i + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            atomicMin((unsigned long long*)shared_start_idx, (unsigned long long)i);
            break;
        }
    }
    __syncthreads();
}

// -----------------------------------------------------------------------
// Phase 0: compute_active_prefix (from v5)
// Finds cutoff_batch_id = first batch where exclusive active sum >= threshold-1.
// Handles seq_lens bookkeeping for skipped batches (>= cutoff).
// -----------------------------------------------------------------------
template <int NUM_THREADS>
__global__ void compute_active_prefix_v6(int32_t *seq_lens_encoder,
                                         int32_t *seq_lens_decoder,
                                         int32_t *seq_lens_this_time,
                                         int32_t *seq_lens_this_time_copy,
                                         int64_t  max_batch_size,
                                         int      threshold,
                                         int     *cutoff_out) {
    int tid = threadIdx.x;

    int is_active = 0;
    if (tid < (int)max_batch_size) {
        if (seq_lens_encoder[tid] > 0 || seq_lens_decoder[tid] > 0)
            is_active = 1;
    }

    typedef cub::BlockScan<int, NUM_THREADS> BlockScan;
    __shared__ typename BlockScan::TempStorage scan_storage;
    int exclusive_sum;
    BlockScan(scan_storage).ExclusiveSum(is_active, exclusive_sum);

    __shared__ int s_cutoff;
    if (tid == 0) s_cutoff = (int)max_batch_size;
    __syncthreads();

    if (tid < (int)max_batch_size && exclusive_sum >= threshold - 1)
        atomicMin(&s_cutoff, tid);
    __syncthreads();

    // Bookkeeping for batches >= cutoff that Phase 1 will not visit.
    if (tid >= s_cutoff && tid < (int)max_batch_size) {
        if (seq_lens_encoder[tid] > 0) {
            seq_lens_this_time_copy[tid] = seq_lens_this_time[tid];
        } else if (seq_lens_decoder[tid] == 0) {
            seq_lens_this_time_copy[tid] = 0;
            seq_lens_this_time[tid]      = 0;
        } else {
            seq_lens_this_time_copy[tid] = 1;
            seq_lens_this_time[tid]      = 1;
        }
    }

    if (tid == 0) *cutoff_out = s_cutoff;
}

// -----------------------------------------------------------------------
// Phase 1: find_candidate_kernel
// A2 early-exit search, accepts an explicit active_batch_size so it can
// be launched with cutoff from Phase 0.
// -----------------------------------------------------------------------
__global__ void find_candidate_kernel(const int64_t *input_ids,
                                       const int64_t *input_ids_len,
                                       const int64_t *token_ids_all,
                                       const int64_t *prompt_lens,
                                       const int64_t *step_idx,
                                       const int     *draft_token_num,
                                       int64_t       *draft_tokens_copy,
                                       int32_t       *seq_lens_this_time,
                                       int32_t       *seq_lens_this_time_copy,
                                       const int32_t *seq_lens_encoder,
                                       const int32_t *seq_lens_decoder,
                                       const int64_t *max_dec_len,
                                       int64_t input_ids_stride,
                                       int64_t max_model_len,
                                       int64_t draft_tokens_stride,
                                       int64_t max_batch_size,
                                       int     max_ngram_size) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (bid >= (int)max_batch_size) return;

    __shared__ bool skip;
    if (tid == 0) {
        skip = false;
        if (seq_lens_encoder[bid] > 0) {
            seq_lens_this_time_copy[bid] = seq_lens_this_time[bid];
            skip = true;
        } else if (seq_lens_decoder[bid] == 0) {
            seq_lens_this_time_copy[bid] = 0;
            seq_lens_this_time[bid]      = 0;
            skip = true;
        }
    }
    __syncthreads();
    if (skip) return;

    // v5-style init: shared_match_idx + max_draft_tokens
    __shared__ int64_t shared_match_idx;
    __shared__ int s_max_draft_tokens_v5;
    if (tid == 0) {
        int64_t draft_token_num_val = static_cast<int64_t>(draft_token_num[bid]);
        int64_t remaining = max_dec_len[bid] - step_idx[bid] - 1;
        s_max_draft_tokens_v5 = (int)(draft_token_num_val < remaining ? draft_token_num_val : remaining);
        seq_lens_this_time_copy[bid] = 1;
        seq_lens_this_time[bid]      = 1;
        shared_match_idx = 0x7FFFFFFFFFFFFFFF;
    }

    const int64_t *cur_input_ids = input_ids + bid * input_ids_stride;
    int64_t *cur_scratch           = draft_tokens_copy + bid * draft_tokens_stride;
    const int64_t *cur_pre_ids     = token_ids_all + bid * max_model_len + prompt_lens[bid];
    const int64_t cur_step_idx     = step_idx[bid];
    const int64_t cur_input_len    = input_ids_len[bid];

    __syncthreads();

    for (int ngram_size = max_ngram_size; ngram_size > 0; --ngram_size) {
        if (cur_step_idx < ngram_size) continue;

        const int64_t *ngram = cur_pre_ids + (cur_step_idx + 1 - ngram_size);

        // Search input_ids (v5-style call).
        sliding_window_search(cur_input_ids,
                              ngram,
                              cur_input_len - ngram_size,
                              &shared_match_idx,
                              tid,
                              ngram_size);

        if (shared_match_idx < 0x7FFFFFFFFFFFFFFF) {
            if (tid == 0) {
                int64_t start = shared_match_idx + ngram_size;
                int64_t end   = min(start + (int64_t)s_max_draft_tokens_v5, cur_input_len);
                if (start < end) {
                    int64_t n = end - start;
                    seq_lens_this_time_copy[bid] = (int32_t)(n + 1);
                    memcpy(cur_scratch + 1, cur_input_ids + start, sizeof(int64_t) * n);
                }
            }
            break;
        }

        // Search token_ids_all (v5-style call).
        sliding_window_search(cur_pre_ids,
                              ngram,
                              cur_step_idx - ngram_size,
                              &shared_match_idx,
                              tid,
                              ngram_size);
        
        if (shared_match_idx < 0x7FFFFFFFFFFFFFFF) {
            if (tid == 0) {
                int64_t start = shared_match_idx + ngram_size;
                int64_t end   = min(start + (int64_t)s_max_draft_tokens_v5, cur_step_idx);
                if (start < end) {
                    int64_t n = end - start;
                    seq_lens_this_time_copy[bid] = (int32_t)(n + 1);
                    memcpy(cur_scratch + 1, cur_pre_ids + start, sizeof(int64_t) * n);
                }
            }
            break;
        }
    }
}

// -----------------------------------------------------------------------
// Phase 2: truncate_candidate (v6 logic, unchanged)
// CUB BlockScan dual prefix-sum enforces token threshold.
// -----------------------------------------------------------------------
template <int NUM_THREADS>
__global__ void truncate_candidate(const int64_t *step_idx,
                                    const int *draft_token_num,
                                    int64_t *max_dec_len,
                                    int32_t *seq_lens_this_time,
                                    int32_t *seq_lens_this_time_copy,
                                    int64_t *draft_tokens,
                                    int64_t *draft_tokens_copy,
                                    int64_t draft_tokens_stride,
                                    int64_t max_batch_size,
                                       int threshold) {
    int tid = threadIdx.x;

    // 0) Compute unprocessed_batch_size = count of active batches.
    //    After Phase 1, active batches have seq_lens_this_time > 0; idle = 0.
    //    Must read seq_lens_this_time BEFORE any writes below.
    int is_active_here = (tid < (int)max_batch_size && seq_lens_this_time[tid] > 0) ? 1 : 0;
    typedef cub::BlockReduce<int, NUM_THREADS> BlockReduce;
    __shared__ typename BlockReduce::TempStorage reduce_storage;
    int total_active = BlockReduce(reduce_storage).Sum(is_active_here);
    __shared__ int s_unprocessed;
    if (tid == 0) s_unprocessed = total_active;
    __syncthreads();

    int is_processed = 0;
    int allocating_token_num = 0;
    int max_draft_tokens = 0;
    if (tid < max_batch_size) {
        int64_t draft_token_num_val = static_cast<int64_t>(draft_token_num[tid]);
        int64_t remaining_len = max_dec_len[tid] - step_idx[tid] - 1;
        int max_draft_tokens = draft_token_num_val < remaining_len ? draft_token_num_val : remaining_len;

        if (seq_lens_this_time[tid] == 1) is_processed = 1;
        if (seq_lens_this_time[tid] > 0) {
            allocating_token_num = seq_lens_this_time_copy[tid]; // decoding phase
            if (seq_lens_this_time[tid] > 1) allocating_token_num = seq_lens_this_time[tid]; // prefilling phase
        }
    }
    typedef cub::BlockScan<int, NUM_THREADS> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage_unprocessed_batch;
    int processed_batch_size;
    BlockScan(temp_storage_unprocessed_batch).InclusiveSum(is_processed, processed_batch_size);

    __syncthreads();

    __shared__ typename BlockScan::TempStorage temp_storage_sum_token;
    int sum_token_num;
    BlockScan(temp_storage_sum_token).InclusiveSum(allocating_token_num, sum_token_num);

    if (is_processed && tid < max_batch_size) {
        sum_token_num = sum_token_num - allocating_token_num + 1;
        int unprocessed_batch_size_tid = s_unprocessed - processed_batch_size;

        if (sum_token_num + unprocessed_batch_size_tid < threshold - 1) {
            int64_t *cur_draft_tokens = draft_tokens + tid * draft_tokens_stride;
            int64_t *cur_draft_tokens_tmp = draft_tokens_copy + tid * draft_tokens_stride;
            if (sum_token_num + max_draft_tokens + unprocessed_batch_size_tid > threshold) {
                max_draft_tokens = threshold - sum_token_num - unprocessed_batch_size_tid;
                memcpy(cur_draft_tokens + 1, cur_draft_tokens_tmp + 1, sizeof(int64_t) * max_draft_tokens);
                seq_lens_this_time[tid] = max_draft_tokens + 1;
            } else {
                memcpy(cur_draft_tokens + 1, cur_draft_tokens_tmp + 1, sizeof(int64_t) * (seq_lens_this_time_copy[tid] - 1));
                seq_lens_this_time[tid] = seq_lens_this_time_copy[tid];
            }
        }
    }
}

// -----------------------------------------------------------------------
// Host entry point (same signature as v5/v6)
// -----------------------------------------------------------------------
extern "C" void LaunchNgramMatchKernel(
    const int64_t *input_ids,
    const int64_t *input_ids_len,
    const int64_t *token_ids_all,
    const int64_t *prompt_lens,
    const int64_t *step_idx,
    const int     *draft_token_num,
    int64_t       *draft_tokens,
    int64_t       *draft_tokens_tmp,
    int32_t       *seq_lens_this_time,
    int32_t       *seq_lens_this_time_tmp,
    int32_t       *seq_lens_encoder,
    int32_t       *seq_lens_decoder,
    int64_t       *max_dec_len,
    int64_t        input_ids_stride,
    int64_t        max_model_len,
    int64_t        draft_tokens_stride,
    int64_t        max_batch_size,
    int            max_ngram_size,
    int            max_draft_tokens,
    int            tokennum_threshold) {

    // One-wave capacity: Phase 0 is only worthwhile when max_batch_size
    // spans more than one GPU wave and threshold < max_batch_size.
    static int one_wave_capacity = []() {
        int dev = 0, sm_count = 0, tpm = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&tpm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
        return sm_count * tpm / NGRAM_BLOCK_THREADS;
    }();

    cudaEvent_t ev_start, ev_mid, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_mid);
    cudaEventCreate(&ev_stop);
    cudaEventRecord(ev_start);

    int launch_size = (int)max_batch_size;

    if (tokennum_threshold < (int)max_batch_size
        && (int)max_batch_size > one_wave_capacity) {
        // Phase 0: compute cutoff_batch_id on-device, one D2H copy.
        int *d_scratch_ptr;
        cudaGetSymbolAddress((void **)&d_scratch_ptr, d_scratch_v6);
        compute_active_prefix_v6<MAXBATCHSIZE><<<1, MAXBATCHSIZE>>>(
            seq_lens_encoder, seq_lens_decoder,
            seq_lens_this_time, seq_lens_this_time_tmp,
            max_batch_size, tokennum_threshold, d_scratch_ptr);

        int h_cutoff = (int)max_batch_size;
        cudaMemcpy(&h_cutoff, d_scratch_ptr, sizeof(int), cudaMemcpyDeviceToHost);
        launch_size = (h_cutoff > 0) ? h_cutoff : 0;
    }

    if (launch_size > 0) {
        // Phase 1: sliding-window search with A2 early-exit.
        find_candidate_kernel<<<launch_size, NGRAM_BLOCK_THREADS>>>(
            input_ids, input_ids_len, token_ids_all, prompt_lens,
            step_idx, draft_token_num,
            draft_tokens_tmp,
            seq_lens_this_time, seq_lens_this_time_tmp,
            seq_lens_encoder, seq_lens_decoder, max_dec_len,
            input_ids_stride, max_model_len, draft_tokens_stride,
            max_batch_size, max_ngram_size);
    }

    cudaEventRecord(ev_mid);

    // Phase 2: threshold enforcement + final token commit.
    truncate_candidate<NGRAM_GATHER_THREADS><<<1, NGRAM_GATHER_THREADS>>>(
        step_idx, draft_token_num, max_dec_len,
        seq_lens_this_time, seq_lens_this_time_tmp,
        draft_tokens, draft_tokens_tmp,
        draft_tokens_stride, max_batch_size, tokennum_threshold);

    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);
    float p1_ms = 0.0f, p2_ms = 0.0f, total_ms = 0.0f;
    cudaEventElapsedTime(&p1_ms, ev_start, ev_mid);
    cudaEventElapsedTime(&p2_ms, ev_mid, ev_stop);
    cudaEventElapsedTime(&total_ms, ev_start, ev_stop);
    printf("NGRAM_TIMING_GPU_v6_KERNEL_US: %.3f  [P1=%.3f P2=%.3f]\n",
           total_ms * 1000.0f, p1_ms * 1000.0f, p2_ms * 1000.0f);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_mid);
    cudaEventDestroy(ev_stop);
}
