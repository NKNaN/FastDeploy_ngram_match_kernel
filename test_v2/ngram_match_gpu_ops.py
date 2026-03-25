import os
import paddle
from paddle.utils.cpp_extension import load

current_dir = os.path.dirname(os.path.abspath(__file__))
gpu_ops_dir = os.path.join(current_dir, "../fastdeploy/gpu_ops")

cpu_source = os.path.join(current_dir, "ngram_match_cpu_test.cc")
gpu_source = os.path.join(current_dir, "ngram_match_gpu.cc")
gpu_kernel_source = os.path.join(current_dir, "ngram_match_kernel.cu")
gpu_v1_source = os.path.join(current_dir, "ngram_match_gpu_v1.cc")
gpu_v1_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v1.cu")

paddle_include_dir = os.path.join(os.path.dirname(paddle.__file__), 'include')
compat_dir = os.path.join(paddle_include_dir, 'paddle', 'phi', 'api', 'include', 'compat')

# Load CPU custom op
custom_ops_cpu = load(
    name="ngram_match_cpu_custom",
    sources=[cpu_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v2 custom op (optimized 1024-thread kernel)
custom_ops_gpu = load(
    name="ngram_match_gpu_custom",
    sources=[gpu_source, gpu_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v1 custom op (naive single-thread kernel)
custom_ops_gpu_v1 = load(
    name="ngram_match_gpu_v1_custom",
    sources=[gpu_v1_source, gpu_v1_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

def ngram_match_cpu(input_ids, input_ids_len, pre_ids, step_idx, draft_token_num, 
                   draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, 
                   max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_cpu.static_op_ngram_match_cpu(
        input_ids.cpu(), input_ids_len.cpu(), pre_ids.cpu(), step_idx.cpu(), draft_token_num.cpu(), 
        draft_tokens.cpu(), seq_lens_this_time.cpu(), seq_lens_encoder.cpu(), seq_lens_decoder.cpu(), 
        max_dec_len.cpu(), max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu(input_ids, input_ids_len, pre_ids, step_idx, draft_token_num, 
                   draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, 
                   max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu.static_op_ngram_match_gpu(
        input_ids, input_ids_len, pre_ids, step_idx, draft_token_num, 
        draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, 
        max_dec_len, max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v1(input_ids, input_ids_len, pre_ids, step_idx, draft_token_num,
                       draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu_v1.static_op_ngram_match_gpu_v1(
        input_ids, input_ids_len, pre_ids, step_idx, draft_token_num,
        draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

class NgramProposerCPU:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num

    def run(self, input_ids, input_ids_len, pre_ids, step_idx, draft_token_num, 
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        return ngram_match_cpu(
            input_ids, input_ids_len, pre_ids, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPU:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num

    def run(self, input_ids, input_ids_len, pre_ids, step_idx, draft_token_num, 
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        return ngram_match_gpu(
            input_ids, input_ids_len, pre_ids, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV1:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num

    def run(self, input_ids, input_ids_len, pre_ids, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        return ngram_match_gpu_v1(
            input_ids, input_ids_len, pre_ids, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )
