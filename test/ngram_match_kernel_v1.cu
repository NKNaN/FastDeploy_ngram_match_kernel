// Naive single-thread GPU kernel for ngram_match (GPU v1 baseline).
// Identical logic to the CPU find_candidate_pred_tokens, but runs as a
// CUDA kernel with <<<1, 1>>> - one thread doing all the work on the GPU.
// Adapted for new API: pre_ids -> token_ids_all + prompt_lens

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

__device__ int d_sum_v1(const int *value, int num) {
    int s = 0;
    for (int i = 0; i <= num; i++) {
        s += value[i];
    }
    return s;
}

__global__ void find_candidate_pred_tokens_kernel_v1(const int64_t *input_ids,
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
    // Single-thread: compute unprocessed_batch_size
    int unprocessed_batch_size = 0;
    for (int b = 0; b < max_batch_size; b++) {
        if (seq_lens_encoder[b] > 0 || seq_lens_decoder[b] > 0) {
            unprocessed_batch_size++;
        }
    }

    for (int batch_idx = 0; batch_idx < max_batch_size; batch_idx++) {
        int cur_max_draft = draft_token_num[batch_idx];
        int64_t remaining = max_dec_len[batch_idx] - step_idx[batch_idx] - 1;
        if (cur_max_draft > remaining) cur_max_draft = (int)remaining;

        if (seq_lens_encoder[batch_idx] > 0) {
            continue;
        } else if (seq_lens_decoder[batch_idx] == 0) {
            seq_lens_this_time[batch_idx] = 0;
            continue;
        }

        const int64_t *cur_input_ids = input_ids + batch_idx * input_ids_stride;
        int64_t *cur_draft_tokens = draft_tokens + batch_idx * draft_tokens_stride;
        // New API: generated tokens start at prompt_lens[batch_idx] within token_ids_all
        const int64_t *cur_pre_ids = token_ids_all + batch_idx * max_model_len + prompt_lens[batch_idx];
        const int64_t cur_step_idx = step_idx[batch_idx];
        const int64_t cur_input_ids_len = input_ids_len[batch_idx];

        seq_lens_this_time[batch_idx] = 1;
        unprocessed_batch_size--;

        int sum_token_num = d_sum_v1(seq_lens_this_time, batch_idx);
        int left_min_token_num = unprocessed_batch_size;

        if (sum_token_num + cur_max_draft + left_min_token_num > threshold) {
            int tmp = threshold - sum_token_num - left_min_token_num;
            if (tmp < cur_max_draft) cur_max_draft = tmp;
        }

        if (sum_token_num + left_min_token_num >= threshold - 1) {
            continue;
        }

        for (int ngram_size = max_ngram_size; ngram_size > 0; --ngram_size) {
            if (cur_step_idx < ngram_size) continue;

            const int64_t *ngram = cur_pre_ids + (cur_step_idx + 1 - ngram_size);

            // Search in input_ids
            bool match_input = false;
            for (int64_t i = 0; i <= cur_input_ids_len - ngram_size; ++i) {
                bool match = true;
                for (int j = 0; j < ngram_size; j++) {
                    if (ngram[j] != cur_input_ids[i + j]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    int64_t start_idx = i + ngram_size;
                    int64_t end_idx = start_idx + cur_max_draft;
                    if (end_idx > cur_input_ids_len) end_idx = cur_input_ids_len;
                    if (start_idx >= end_idx) continue;

                    int64_t n = end_idx - start_idx;
                    seq_lens_this_time[batch_idx] = n + 1;
                    for (int64_t k = 0; k < n; k++) {
                        cur_draft_tokens[1 + k] = cur_input_ids[start_idx + k];
                    }
                    ngram_size = 0;  // break outer loop
                    match_input = true;
                    break;
                }
            }

            if (!match_input) {
                // Search in pre_ids (generated tokens)
                for (int64_t i = 0; i <= cur_step_idx - ngram_size; ++i) {
                    bool match = true;
                    for (int j = 0; j < ngram_size; j++) {
                        if (ngram[j] != cur_pre_ids[i + j]) {
                            match = false;
                            break;
                        }
                    }
                    if (match) {
                        int64_t start_idx = i + ngram_size;
                        int64_t end_idx = start_idx + cur_max_draft;
                        if (end_idx > cur_step_idx) end_idx = cur_step_idx;
                        if (start_idx >= end_idx) continue;

                        int64_t n = end_idx - start_idx;
                        seq_lens_this_time[batch_idx] = n + 1;
                        for (int64_t k = 0; k < n; k++) {
                            cur_draft_tokens[1 + k] = cur_pre_ids[start_idx + k];
                        }
                        ngram_size = 0;
                        break;
                    }
                }
            }
        }
    }
}

extern "C" void LaunchNgramMatchKernelV1(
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

    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);
    cudaEventRecord(ev_start);

    find_candidate_pred_tokens_kernel_v1<<<1, 1>>>(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
        max_dec_len, input_ids_stride, max_model_len, draft_tokens_stride,
        max_batch_size, max_ngram_size, max_draft_tokens, tokennum_threshold);

    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    printf("NGRAM_TIMING_GPU_V1_KERNEL_US: %.3f\n", ms * 1000.0f);
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
}
