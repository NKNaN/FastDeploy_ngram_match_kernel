// GPU v2 kernel: 1024-thread single-block parallel ngram search.
// Adapted for new API: pre_ids -> token_ids_all + prompt_lens

#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cub/cub.cuh>
#include <cuda_runtime.h>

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
__global__ void find_candidate_pred_tokens_kernel_impl(const int64_t *input_ids,
                                                  const int64_t *input_ids_len,
                                                  const int64_t *token_ids_all,
                                                  const int64_t *prompt_lens,
                                                  const int64_t *step_idx,
                                                  const int *draft_token_num,
                                                  int64_t *draft_tokens,
                                                  int32_t *seq_lens_this_time,
                                                  int32_t *seq_lens_encoder,
                                                  int32_t *seq_lens_decoder,
                                                  int64_t *max_dec_len,
                                                  int64_t input_ids_stride,
                                                  int64_t max_model_len,
                                                  int64_t draft_tokens_stride,
                                                  int64_t max_batch_size,
                                                  int max_ngram_size,
                                                  int max_draft_tokens,
                                                  int threshold) {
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

    __shared__ bool shared_skip_batch;
    __shared__ int shared_max_draft_tokens;
    __shared__ int64_t shared_match_idx;
    for (int batch_idx = 0; batch_idx < max_batch_size; batch_idx++) {
        if (tid == 0) {
            shared_skip_batch = false;
            int64_t draft_token_num_val = static_cast<int64_t>(draft_token_num[batch_idx]);
            int64_t remaining_len = max_dec_len[batch_idx] - step_idx[batch_idx] - 1;
            shared_max_draft_tokens = draft_token_num_val < remaining_len ? draft_token_num_val : remaining_len;

            if (seq_lens_encoder[batch_idx] > 0) {
                shared_skip_batch = true;
            } else if (seq_lens_decoder[batch_idx] == 0) {
                seq_lens_this_time[batch_idx] = 0;
                shared_skip_batch = true;
            }

            if (!shared_skip_batch) {
                seq_lens_this_time[batch_idx] = 1;
                unprocessed_batch_size--;

                auto sum_token_num = sum(seq_lens_this_time, batch_idx);

                if (sum_token_num + shared_max_draft_tokens + unprocessed_batch_size > threshold) {
                    int tmp_max_draft_tokens = threshold - sum_token_num - unprocessed_batch_size;
                    shared_max_draft_tokens = tmp_max_draft_tokens < shared_max_draft_tokens ? tmp_max_draft_tokens : shared_max_draft_tokens;
                }

                if (sum_token_num + unprocessed_batch_size >= threshold - 1) {
                    shared_skip_batch = true;
                }
            }
        }
        __syncthreads();

        if (!shared_skip_batch) {
            const int64_t *cur_input_ids = input_ids + batch_idx * input_ids_stride;
            int64_t *cur_draft_tokens = draft_tokens + batch_idx * draft_tokens_stride;
            // New API: generated tokens start at prompt_lens[batch_idx] within token_ids_all
            const int64_t *cur_pre_ids = token_ids_all + batch_idx * max_model_len + prompt_lens[batch_idx];
            const int64_t cur_step_idx = step_idx[batch_idx];
            const int64_t cur_input_ids_len = input_ids_len[batch_idx];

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
                        int64_t end_idx_cand = start_idx + shared_max_draft_tokens;
                        int64_t end_idx = end_idx_cand < cur_input_ids_len ? end_idx_cand : cur_input_ids_len;
                        if (start_idx < end_idx) {
                            int64_t cur_draft_token_num = end_idx - start_idx;

                            seq_lens_this_time[batch_idx] = cur_draft_token_num + 1;
                            memcpy(cur_draft_tokens + 1, cur_input_ids + start_idx, sizeof(int64_t) * cur_draft_token_num);
                        }
                    }
                    __syncthreads();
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
                        int64_t end_idx_cand = start_idx + shared_max_draft_tokens;
                        int64_t end_idx = end_idx_cand < cur_step_idx ? end_idx_cand : cur_step_idx;
                        if (start_idx < end_idx) {
                            int64_t cur_draft_token_num = end_idx - start_idx;

                            seq_lens_this_time[batch_idx] = cur_draft_token_num + 1;
                            memcpy(cur_draft_tokens + 1, cur_pre_ids + start_idx, sizeof(int64_t) * cur_draft_token_num);
                        }
                    }
                    __syncthreads();
                    break;
                }
            }
        }
    }
}

extern "C" void LaunchNgramMatchKernel(
    const int64_t *input_ids,
    const int64_t *input_ids_len,
    const int64_t *token_ids_all,
    const int64_t *prompt_lens,
    const int64_t *step_idx,
    const int *draft_token_num,
    int64_t *draft_tokens,
    int32_t *seq_lens_this_time,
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

    const int NTHREADS = 1024;
    dim3 blockSize(NTHREADS);

    cudaEvent_t _ev_start, _ev_stop;
    cudaEventCreate(&_ev_start);
    cudaEventCreate(&_ev_stop);
    cudaEventRecord(_ev_start);

    find_candidate_pred_tokens_kernel_impl<NTHREADS><<<1, blockSize>>>(
        input_ids,
        input_ids_len,
        token_ids_all,
        prompt_lens,
        step_idx,
        draft_token_num,
        draft_tokens,
        seq_lens_this_time,
        seq_lens_encoder,
        seq_lens_decoder,
        max_dec_len,
        input_ids_stride,
        max_model_len,
        draft_tokens_stride,
        max_batch_size,
        max_ngram_size,
        max_draft_tokens,
        tokennum_threshold);

    cudaEventRecord(_ev_stop);
    cudaEventSynchronize(_ev_stop);
    float _gpu_kernel_ms = 0.0f;
    cudaEventElapsedTime(&_gpu_kernel_ms, _ev_start, _ev_stop);
    printf("NGRAM_TIMING_GPU_KERNEL_US: %.3f\n", _gpu_kernel_ms * 1000.0f);
    cudaEventDestroy(_ev_start);
    cudaEventDestroy(_ev_stop);
}
