#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

__device__ int d_unprocessed_batch_size_static;

__device__ int sum(const int *value, int num) {
    int sum_value = 0;
    for (int i = 0; i <= num; i++) {
        sum_value += value[i];
    }
    return sum_value;
}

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

template <int NUM_THREADS>
__global__ void count_unprocessed_batch_size(int32_t *seq_lens_encoder,
                                            int32_t *seq_lens_decoder,
                                            int32_t *unprocessed_batch_size_global,
                                            int64_t max_batch_size) {
    int tid = threadIdx.x;

    typedef cub::BlockReduce<int, NUM_THREADS> BlockReduce;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int is_unprocessed = 0;
    if(tid < max_batch_size) {
        if (seq_lens_encoder[tid] > 0 || seq_lens_decoder[tid] > 0) {
            is_unprocessed = 1;
        }
    }

    int unprocessed_batch_size = BlockReduce(temp_storage).Sum(is_unprocessed);
    if (tid == 0) {
        *unprocessed_batch_size_global = unprocessed_batch_size;
    }
}

// count unprocessed in block 0, then run find_candidate in parallel
template <int NUM_THREADS>
__global__ void count_and_find_candidate_kernel(const int64_t *input_ids,
                                                  const int64_t *input_ids_len,
                                                  const int64_t *pre_ids,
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
                                                  int64_t pre_ids_stride,
                                                  int64_t draft_tokens_stride,
                                                  int max_ngram_size,
                                                  int max_draft_tokens,
                                                  int32_t *unprocessed_batch_size_global,
                                                  int64_t max_batch_size) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    
    // count unprocessed
    if (bid == 0) {
        typedef cub::BlockReduce<int, NUM_THREADS> BlockReduce;
        __shared__ typename BlockReduce::TempStorage temp_storage;

        int is_unprocessed = 0;
        if(tid < max_batch_size) {
            if (seq_lens_encoder[tid] > 0 || seq_lens_decoder[tid] > 0) {
                is_unprocessed = 1;
            }
        }

        int unprocessed_batch_size = BlockReduce(temp_storage).Sum(is_unprocessed);
        if (tid == 0) {
            *unprocessed_batch_size_global = unprocessed_batch_size;
        }
        return;  // Block 0 exits after counting
    }
    
    // find_candidate in parallel
    int actual_bid = bid - 1;
    if (actual_bid >= max_batch_size) return;
    
    __shared__ bool skip;
    if (tid == 0) {
        skip = false;
        if (seq_lens_encoder[actual_bid] > 0) {
            seq_lens_this_time_copy[actual_bid] = seq_lens_this_time[actual_bid];
            skip = true;
        } else if (seq_lens_decoder[actual_bid] == 0) {
            skip = true;
            seq_lens_this_time_copy[actual_bid] = 0;
            seq_lens_this_time[actual_bid] = 0;
        }
    }
    __syncthreads();

    if (!skip) {
        __shared__ int64_t shared_match_idx;
        if (tid == 0) {
            int64_t draft_token_num_val = static_cast<int64_t>(draft_token_num[actual_bid]);
            int64_t remaining_len = max_dec_len[actual_bid] - step_idx[actual_bid] - 1;
            max_draft_tokens = draft_token_num_val < remaining_len ? draft_token_num_val : remaining_len;
            seq_lens_this_time_copy[actual_bid] = 1;
            seq_lens_this_time[actual_bid] = 1;
        }

        const int64_t *cur_input_ids = input_ids + actual_bid * input_ids_stride;
        int64_t *cur_draft_tokens_tmp = draft_tokens_copy + actual_bid * draft_tokens_stride;
        const int64_t *cur_pre_ids = pre_ids + actual_bid * pre_ids_stride;
        const int64_t cur_step_idx = step_idx[actual_bid];
        const int64_t cur_input_ids_len = input_ids_len[actual_bid];

        for (int ngram_size = max_ngram_size; ngram_size > 0; --ngram_size) {
            if (cur_step_idx < ngram_size) {
                continue;
            }
            const int64_t *ngram = cur_pre_ids + (cur_step_idx + 1 - ngram_size);
            
            if (tid == 0) shared_match_idx = 0x7FFFFFFFFFFFFFFF;
            __syncthreads();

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
                        seq_lens_this_time_copy[actual_bid] = cur_draft_token_num + 1;
                        memcpy(cur_draft_tokens_tmp + 1, cur_input_ids + start_idx, sizeof(int64_t) * cur_draft_token_num);
                    }
                }
                break;
            }

            if (tid == 0) shared_match_idx = 0x7FFFFFFFFFFFFFFF;
            __syncthreads();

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
                        seq_lens_this_time_copy[actual_bid] = cur_draft_token_num + 1;
                        memcpy(cur_draft_tokens_tmp + 1, cur_pre_ids + start_idx, sizeof(int64_t) * cur_draft_token_num);
                    }
                }
                break;
            }
        }
    }
}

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
                                    int threshold,
                                    int32_t *unprocessed_batch_size_global) {
    int tid = threadIdx.x;
    int is_processed = 0;
    int allocating_token_num = 0;
    // recompute max_draft_tokens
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
    // prefix sum to get unprocessed_batch_size for each seqence
    // unprocessed_batch_size only decrease in decoding phase. i.e. only when seq_lens_this_time == 1
    typedef cub::BlockScan<int, NUM_THREADS> BlockScan;
    __shared__ typename BlockScan::TempStorage temp_storage_unprocessed_batch;
    int processed_batch_size;
    BlockScan(temp_storage_unprocessed_batch).InclusiveSum(is_processed, processed_batch_size);
    
    __syncthreads();
    
    // prefix sum to get sum_token_num
    __shared__ typename BlockScan::TempStorage temp_storage_sum_token;
    int sum_token_num;
    BlockScan(temp_storage_sum_token).InclusiveSum(allocating_token_num, sum_token_num);
    
    // truncation
    if (is_processed && tid < max_batch_size) {
        sum_token_num = sum_token_num - allocating_token_num + 1; // roll back before find candidate (in decoding phase)
        int unprocessed_batch_size_tid = *unprocessed_batch_size_global - processed_batch_size;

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

__global__ void find_candidate_pred_tokens_kernel_impl(const int64_t *input_ids,
                                                  const int64_t *input_ids_len,
                                                  const int64_t *pre_ids,
                                                  const int64_t *step_idx,
                                                  const int *draft_token_num,
                                                  int64_t *draft_tokens,
                                                  int64_t *draft_tokens_copy,
                                                  int32_t *seq_lens_this_time, // record whether skip batch
                                                  int32_t *seq_lens_this_time_copy, // record draft token num allocated in phase 1
                                                  int32_t *seq_lens_encoder,
                                                  int32_t *seq_lens_decoder,
                                                  int64_t *max_dec_len,
                                                  int64_t input_ids_stride,
                                                  int64_t pre_ids_stride,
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
        }

        const int64_t *cur_input_ids = input_ids + bid * input_ids_stride;
        int64_t *cur_draft_tokens_tmp = draft_tokens_copy + bid * draft_tokens_stride;
        const int64_t *cur_pre_ids = pre_ids + bid * pre_ids_stride;
        const int64_t cur_step_idx = step_idx[bid];
        const int64_t cur_input_ids_len = input_ids_len[bid];

        for (int ngram_size = max_ngram_size; ngram_size > 0; --ngram_size) {
            if (cur_step_idx < ngram_size) {
                continue;
            }
            const int64_t *ngram = cur_pre_ids + (cur_step_idx + 1 - ngram_size);
            
            if (tid == 0) shared_match_idx = 0x7FFFFFFFFFFFFFFF;
            __syncthreads();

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

            if (tid == 0) shared_match_idx = 0x7FFFFFFFFFFFFFFF;
            __syncthreads();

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

extern "C" void LaunchNgramMatchKernel(
    const int64_t *input_ids,
    const int64_t *input_ids_len,
    const int64_t *pre_ids,
    const int64_t *step_idx,
    const int *draft_token_num,
    int64_t *draft_tokens,
    int64_t *draft_tokens_tmp, // copy of draft_tokens
    int32_t *seq_lens_this_time,
    int32_t *seq_lens_this_time_tmp, // copy of seq_lens_this_time
    int32_t *seq_lens_encoder,
    int32_t *seq_lens_decoder,
    int64_t *max_dec_len,
    int64_t input_ids_stride,
    int64_t pre_ids_stride,
    int64_t draft_tokens_stride,
    int64_t max_batch_size,
    int max_ngram_size,
    int max_draft_tokens,
    int tokennum_threshold) {

    const int NTHREADS = 1024;

    cudaEvent_t _ev_start, _ev_stop;
    cudaEventCreate(&_ev_start);
    cudaEventCreate(&_ev_stop);
    cudaEventRecord(_ev_start);

    // Use persistent __device__ variable - no allocation on the hot path.
    int* d_unprocessed_batch_size;
    cudaGetSymbolAddress((void **)&d_unprocessed_batch_size, d_unprocessed_batch_size_static);

    // Launch fused kernel: block 0 counts unprocessed, blocks 1..max_batch_size find candidates in parallel
    count_and_find_candidate_kernel<NTHREADS><<<max_batch_size + 1, 1024>>>(
        input_ids,
        input_ids_len,
        pre_ids,
        step_idx,
        draft_token_num,
        draft_tokens,
        draft_tokens_tmp,
        seq_lens_this_time,
        seq_lens_this_time_tmp,
        seq_lens_encoder,
        seq_lens_decoder,
        max_dec_len,
        input_ids_stride,
        pre_ids_stride,
        draft_tokens_stride,
        max_ngram_size,
        max_draft_tokens,
        d_unprocessed_batch_size,
        max_batch_size);

    truncate_candidate<NTHREADS><<<1, 1024>>>(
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
        tokennum_threshold,
        d_unprocessed_batch_size);

    cudaEventRecord(_ev_stop);
    cudaEventSynchronize(_ev_stop);
    float _gpu_kernel_ms = 0.0f;
    cudaEventElapsedTime(&_gpu_kernel_ms, _ev_start, _ev_stop);
    printf("NGRAM_TIMING_GPU_V3_KERNEL_US: %.3f\n", _gpu_kernel_ms * 1000.0f);
    cudaEventDestroy(_ev_start);
    cudaEventDestroy(_ev_stop);
}