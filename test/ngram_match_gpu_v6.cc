// PaddlePaddle custom op wrapper for GPU v6 (PR #7136 architecture).
// Two-phase fully on-device pipeline:
//   Phase 1 - <<<bsz, 1024>>> parallel search with template-specialized
//              ngram match + A2 early-exit + register-cached ngram tokens.
//   Phase 2 - <<<1, 1024>>> CUB BlockScan threshold truncation.
// Zero CPU<->GPU synchronisation points per call.

#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include "paddle/extension.h"

#ifndef PD_BUILD_STATIC_OP
#define PD_BUILD_STATIC_OP(name) PD_BUILD_OP(static_op_##name)
#endif

extern "C" void LaunchNgramMatchKernel(
    const int64_t *input_ids,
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
    int64_t max_batch_size,
    int max_ngram_size,
    int max_draft_tokens,
    int tokennum_threshold);

void NgramMatchCUDALaunch(const paddle::Tensor &input_ids,
        const paddle::Tensor &input_ids_len,
        const paddle::Tensor &token_ids_all,
        const paddle::Tensor &prompt_lens,
        const paddle::Tensor &step_idx,
        const paddle::Tensor &draft_token_num,
        const paddle::Tensor &draft_tokens,
        const paddle::Tensor &draft_tokens_copy,
        const paddle::Tensor &seq_lens_this_time,
        const paddle::Tensor &seq_lens_this_time_copy,
        const paddle::Tensor &seq_lens_encoder,
        const paddle::Tensor &seq_lens_decoder,
        const paddle::Tensor &max_dec_len,
        const int max_ngram_size,
        const int max_draft_tokens) {

    auto input_ids_shape = input_ids.shape();
    const int64_t input_ids_stride = input_ids_shape[1];

    const int64_t max_model_len = token_ids_all.shape()[1];

    auto draft_tokens_shape = draft_tokens.shape();
    const int64_t draft_tokens_stride = draft_tokens_shape[1];

    const int64_t max_batch_size = seq_lens_this_time.shape()[0];

    int tokennum_threshold = 128;
    char *env_var = getenv("INFER_WITH_REFERENCE_TOKENUM_THRESHOLD");
    if (env_var) {
        tokennum_threshold = std::stoi(env_var);
    }

    LaunchNgramMatchKernel(
        input_ids.data<int64_t>(),
        input_ids_len.data<int64_t>(),
        token_ids_all.data<int64_t>(),
        prompt_lens.data<int64_t>(),
        step_idx.data<int64_t>(),
        draft_token_num.data<int>(),
        const_cast<int64_t *>(draft_tokens.data<int64_t>()),
        const_cast<int64_t *>(draft_tokens_copy.data<int64_t>()),
        const_cast<int32_t *>(seq_lens_this_time.data<int32_t>()),
        const_cast<int32_t *>(seq_lens_this_time_copy.data<int32_t>()),
        const_cast<int32_t *>(seq_lens_encoder.data<int32_t>()),
        const_cast<int32_t *>(seq_lens_decoder.data<int32_t>()),
        const_cast<int64_t *>(max_dec_len.data<int64_t>()),
        input_ids_stride,
        max_model_len,
        draft_tokens_stride,
        max_batch_size,
        max_ngram_size,
        max_draft_tokens,
        tokennum_threshold);
}

PD_BUILD_STATIC_OP(ngram_match_gpu_v6)
        .Inputs({"input_ids",
                "input_ids_len",
                "token_ids_all",
                "prompt_lens",
                "step_idx",
                "draft_token_num",
                "draft_tokens",
                "draft_tokens_copy",
                "seq_lens_this_time",
                "seq_lens_this_time_copy",
                "seq_lens_encoder",
                "seq_lens_decoder",
                "max_dec_len"})
        .Attrs({"max_ngram_size: int", "max_draft_tokens: int"})
        .Outputs({"draft_tokens_out", "seq_lens_this_time_out"})
        .SetKernelFn(PD_KERNEL(NgramMatchCUDALaunch))
        .SetInplaceMap({{"draft_tokens", "draft_tokens_out"}, {"seq_lens_this_time", "seq_lens_this_time_out"}});
