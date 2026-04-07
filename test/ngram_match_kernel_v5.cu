// GPU v5 kernel: v3 + active-prefix early cutoff.
//
// When threshold < max_batch_size:
//   Phase 0 (compute_active_prefix <<<1, 1024>>>) finds cutoff_batch_id =
//   first batch where active prefix sum >= threshold. A D2H copy brings the
//   cutoff to the host, and Phase 1 launches only cutoff_batch_id blocks,
//   eliminating wasted GPU waves. Phase 0 handles bookkeeping for skipped
//   batches.
//
// When threshold >= max_batch_size:
//   All batches are within the token budget. Phase 0 is skipped entirely.
//   Phase 1 launches max_batch_size blocks (same as v3).
//
// Phase 2 (truncate_candidate <<<1, 1024>>>) computes unprocessed_batch_size
// internally via a BlockReduce on seq_lens_this_time, so Phase 0 no longer
// needs to write that value.

#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

// Persistent device storage (avoids per-call cudaMalloc).
// Stores cutoff_batch_id (set by Phase 0 when threshold < max_batch_size).
__device__ int d_scratch;

__device__ void sliding_window_search(const int64_t* cur_input_ids,
                                      const int64_t* ngram,
                                      const int64_t search_len,
                                      int64_t* shared_start_idx,
                                      int tid,
                                      int ngram_size) {
    for (int64_t i = tid; i <= search_len; i += blockDim.x) {
        bool match = true;
        for (int j = 0; j < ngram_size; ++j) {
            if (ngram[j] != cur_input_ids[i + j]) {
                match = false;
                break;
            }
        }
        if (match) {
            atomicMin((unsigned long long*)shared_start_idx, (unsigned long long)i);
            break;
        }
    }
}


// --- Phase 0: compute cutoff_batch_id + bookkeeping for skipped batches ------
// "active" = (encoder > 0 || decoder > 0), i.e. not an idle slot.
// Loose estimate: each active batch uses >=1 token, so batch i is worthwhile
// only if active_prefix_exclusive[i] < threshold - 1.
// Computes cutoff_batch_id = first batch where exclusive_sum >= threshold - 1.
// Phase 1 will only launch cutoff_batch_id blocks (instead of max_batch_size).
// Also handles seq_lens bookkeeping for batches >= cutoff, since Phase 1
// won't process them.
template <int NUM_THREADS>
__global__ void compute_active_prefix(int32_t *seq_lens_encoder,
                                      int32_t *seq_lens_decoder,
                                      int32_t *seq_lens_this_time,
                                      int32_t *seq_lens_this_time_copy,
                                      int64_t max_batch_size,
                                      int threshold,
                                      int *cutoff_out) {        // scalar: cutoff_batch_id
    int tid = threadIdx.x;

    // 1) Each thread loads is_active for its batch index
    int is_active = 0;
    if (tid < max_batch_size) {
        if (seq_lens_encoder[tid] > 0 || seq_lens_decoder[tid] > 0) {
            is_active = 1;
        }
    }

    // 2) Exclusive prefix sum of is_active across the block
    typedef cub::BlockScan<int, NUM_THREADS> BlockScan;
    __shared__ typename BlockScan::TempStorage scan_storage;
    int exclusive_sum;
    BlockScan(scan_storage).ExclusiveSum(is_active, exclusive_sum);

    // 3) Find cutoff: first batch index where exclusive_sum >= threshold - 1
    __shared__ int s_cutoff;
    if (tid == 0) s_cutoff = (int)max_batch_size;
    __syncthreads();

    if (tid < max_batch_size && exclusive_sum >= threshold - 1) {
        atomicMin(&s_cutoff, tid);
    }
    __syncthreads();

    // 4) Handle bookkeeping for batches >= cutoff (Phase 1 won't touch them)
    if (tid >= s_cutoff && tid < max_batch_size) {
        if (seq_lens_encoder[tid] > 0) {
            seq_lens_this_time_copy[tid] = seq_lens_this_time[tid];
        } else if (seq_lens_decoder[tid] == 0) {
            seq_lens_this_time_copy[tid] = 0;
            seq_lens_this_time[tid] = 0;
        } else {
            seq_lens_this_time_copy[tid] = 1;
            seq_lens_this_time[tid] = 1;
        }
    }

    // 5) Write cutoff_batch_id for host D2H copy
    if (tid == 0) {
        *cutoff_out = s_cutoff;
    }
}


// --- Phase 1: find_candidate ------------------------------------------------
// When threshold >= max_batch_size: launches max_batch_size blocks (no Phase 0).
// When threshold <  max_batch_size: launches h_cutoff blocks only (Phase 0
//   handled bookkeeping for batches >= h_cutoff).
__global__ void find_candidate_kernel(const int64_t *input_ids,
                                      const int64_t *input_ids_len,
                                      const int64_t *token_ids_all,
                                      const int64_t *prompt_lens,
                                      const int64_t *step_idx,
                                      const int *draft_token_num,
                                      int64_t *draft_tokens,
                                      int64_t *draft_tokens_copy,
                                      int32_t *seq_lens_this_time,
                                      int32_t *seq_lens_this_time_copy,
                                      int32_t *seq_lens_encoder,
                                      int32_t *seq_lens_decoder,
                                      int64_t *max_dec_len,
                                      int64_t input_ids_stride,
                                      int64_t max_model_len,
                                      int64_t draft_tokens_stride,
                                      int max_ngram_size,
                                      int max_draft_tokens) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    __shared__ bool skip;
    if (tid == 0) {
        skip = false;
        if (seq_lens_encoder[bid] > 0) {
            seq_lens_this_time_copy[bid] = seq_lens_this_time[bid];
            skip = true;
        } else if (seq_lens_decoder[bid] == 0) {
            skip = true;
            seq_lens_this_time_copy[bid] = 0;
            seq_lens_this_time[bid] = 0;
        }
    }
    __syncthreads();

    if (!skip) {
        __shared__ int64_t shared_match_idx;
        if (tid == 0) {
            int64_t draft_token_num_val = static_cast<int64_t>(draft_token_num[bid]);
            int64_t remaining_len = max_dec_len[bid] - step_idx[bid] - 1;
            max_draft_tokens = draft_token_num_val < remaining_len ? draft_token_num_val : remaining_len;
            seq_lens_this_time_copy[bid] = 1;
            seq_lens_this_time[bid] = 1;
            shared_match_idx = 0x7FFFFFFFFFFFFFFF;
        }

        const int64_t *cur_input_ids = input_ids + bid * input_ids_stride;
        int64_t *cur_draft_tokens_tmp = draft_tokens_copy + bid * draft_tokens_stride;
        const int64_t *cur_pre_ids = token_ids_all + bid * max_model_len + prompt_lens[bid];
        const int64_t cur_step_idx = step_idx[bid];
        const int64_t cur_input_ids_len = input_ids_len[bid];

        __syncthreads();

        for (int ngram_size = max_ngram_size; ngram_size > 0; --ngram_size) {
            if (cur_step_idx < ngram_size) {
                continue;
            }
            const int64_t *ngram = cur_pre_ids + (cur_step_idx + 1 - ngram_size);

            // Search input_ids
            sliding_window_search(cur_input_ids,
                                  ngram,
                                  cur_input_ids_len - ngram_size,
                                  &shared_match_idx,
                                  tid,
                                  ngram_size);
            __syncthreads();

            if (shared_match_idx < 0x7FFFFFFFFFFFFFFF) {
                if (tid == 0) {
                    int64_t start_idx = shared_match_idx + ngram_size;
                    int64_t end_idx_cand = start_idx + max_draft_tokens;
                    int64_t end_idx = end_idx_cand < cur_input_ids_len ? end_idx_cand : cur_input_ids_len;
                    if (start_idx < end_idx) {
                        int64_t cur_draft_token_num = end_idx - start_idx;
                        seq_lens_this_time_copy[bid] = cur_draft_token_num + 1;
                        memcpy(cur_draft_tokens_tmp + 1, cur_input_ids + start_idx, sizeof(int64_t) * cur_draft_token_num);
                    }
                }
                break;
            }

            // Search token_ids_all (pre_ids region)
            sliding_window_search(cur_pre_ids,
                                  ngram,
                                  cur_step_idx - ngram_size,
                                  &shared_match_idx,
                                  tid,
                                  ngram_size);
            __syncthreads();

            if (shared_match_idx < 0x7FFFFFFFFFFFFFFF) {
                if (tid == 0) {
                    int64_t start_idx = shared_match_idx + ngram_size;
                    int64_t end_idx_cand = start_idx + max_draft_tokens;
                    int64_t end_idx = end_idx_cand < cur_step_idx ? end_idx_cand : cur_step_idx;
                    if (start_idx < end_idx) {
                        int64_t cur_draft_token_num = end_idx - start_idx;
                        seq_lens_this_time_copy[bid] = cur_draft_token_num + 1;
                        memcpy(cur_draft_tokens_tmp + 1, cur_pre_ids + start_idx, sizeof(int64_t) * cur_draft_token_num);
                    }
                }
                break;
            }
        }
    }
}


// --- Phase 2: truncate_candidate -------------------------------------------
// Computes unprocessed_batch_size internally via BlockReduce on seq_lens_this_time.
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
                                    int max_draft_tokens,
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
    if (tid < max_batch_size) {
        int64_t draft_token_num_val = static_cast<int64_t>(draft_token_num[tid]);
        int64_t remaining_len = max_dec_len[tid] - step_idx[tid] - 1;
        max_draft_tokens = draft_token_num_val < remaining_len ? draft_token_num_val : remaining_len;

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


// --- Host entry point --------------------------------------------------------
extern "C" void LaunchNgramMatchKernel(
    const int64_t *input_ids,
    const int64_t *input_ids_len,
    const int64_t *token_ids_all,
    const int64_t *prompt_lens,
    const int64_t *step_idx,
    const int *draft_token_num,
    int64_t *draft_tokens,
    int64_t *draft_tokens_tmp,
    int32_t *seq_lens_this_time,
    int32_t *seq_lens_this_time_tmp,
    int32_t *seq_lens_encoder,
    int32_t *seq_lens_decoder,
    int64_t *max_dec_len,
    int64_t input_ids_stride,
    int64_t max_model_len,
    int64_t draft_tokens_stride,
    int64_t max_batch_size,
    int max_ngram_size,
    int max_draft_tokens,
    int tokennum_threshold) {

    const int MAXBATCHSIZE = 1024;

    // Optimal block size for find_candidate_kernel on this device.
    // NUM_THREADS template arg is unused inside find_candidate_kernel (uses
    // blockDim.x throughout), so any instantiation gives correct occupancy.
    // static int find_block_size = []() {
    //     int min_grid, bs;
    //     cudaOccupancyMaxPotentialBlockSize(&min_grid, &bs,
    //         find_candidate_kernel);
    //     return bs;
    // }();
    static int find_block_size = 1024;

    // One-wave capacity: number of find_candidate_kernel blocks that fit in a
    // single GPU wave. Uses find_block_size (not a hardcoded 1024) so the
    // branch condition is consistent with the actual launch configuration.
    static int one_wave_capacity = []() {
        int dev = 0, sm_count = 0, tpm = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&tpm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
        return sm_count * tpm / find_block_size;
    }();

    cudaEvent_t _ev_start, _ev_stop;
    cudaEventCreate(&_ev_start);
    cudaEventCreate(&_ev_stop);
    cudaEventRecord(_ev_start);

    // Phase 0/1: if threshold >= max_batch_size, all batches are within budget
    //            so Phase 0 is skipped entirely. Also skip if max_batch_size fits
    //            within a single GPU wave (D2H won't reduce wave count).
    if (tokennum_threshold >= (int)max_batch_size
        || (int)max_batch_size <= one_wave_capacity) {
        // Skip Phase 0: all batches within budget. Launch full grid directly.
        find_candidate_kernel<<<max_batch_size, find_block_size>>>(
            input_ids, input_ids_len, token_ids_all, prompt_lens,
            step_idx, draft_token_num,
            draft_tokens, draft_tokens_tmp,
            seq_lens_this_time, seq_lens_this_time_tmp,
            seq_lens_encoder, seq_lens_decoder, max_dec_len,
            input_ids_stride, max_model_len, draft_tokens_stride,
            max_ngram_size, max_draft_tokens);
    } else {
        // Phase 0: compute cutoff_batch_id + bookkeeping for skipped batches
        int* d_scratch_ptr;
        cudaGetSymbolAddress((void **)&d_scratch_ptr, d_scratch);
        compute_active_prefix<MAXBATCHSIZE><<<1, MAXBATCHSIZE>>>(
            seq_lens_encoder,
            seq_lens_decoder,
            seq_lens_this_time,
            seq_lens_this_time_tmp,
            max_batch_size,
            tokennum_threshold,
            d_scratch_ptr);

        // D2H: get cutoff to determine Phase 1 grid size
        int h_cutoff;
        cudaMemcpy(&h_cutoff, d_scratch_ptr, sizeof(int), cudaMemcpyDeviceToHost);
        if (h_cutoff > 0) {
            find_candidate_kernel<<<h_cutoff, find_block_size>>>(
                input_ids, input_ids_len, token_ids_all, prompt_lens,
                step_idx, draft_token_num,
                draft_tokens, draft_tokens_tmp,
                seq_lens_this_time, seq_lens_this_time_tmp,
                seq_lens_encoder, seq_lens_decoder, max_dec_len,
                input_ids_stride, max_model_len, draft_tokens_stride,
                max_ngram_size, max_draft_tokens);
        }
    }

    // Phase 2: truncate candidates (unprocessed_batch_size computed internally)
    truncate_candidate<MAXBATCHSIZE><<<1, MAXBATCHSIZE>>>(
        step_idx,
        draft_token_num,
        max_dec_len,
        seq_lens_this_time,
        seq_lens_this_time_tmp,
        draft_tokens,
        draft_tokens_tmp,
        draft_tokens_stride,
        max_batch_size,
        max_draft_tokens,
        tokennum_threshold);

    cudaEventRecord(_ev_stop);
    cudaEventSynchronize(_ev_stop);
    float _gpu_kernel_ms = 0.0f;
    cudaEventElapsedTime(&_gpu_kernel_ms, _ev_start, _ev_stop);
    printf("NGRAM_TIMING_GPU_V5_KERNEL_US: %.3f\n", _gpu_kernel_ms * 1000.0f);
    cudaEventDestroy(_ev_start);
    cudaEventDestroy(_ev_stop);
}
