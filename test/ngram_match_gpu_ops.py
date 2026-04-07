import os
import paddle
from paddle.utils.cpp_extension import load

current_dir = os.path.dirname(os.path.abspath(__file__))

cpu_source = os.path.join(current_dir, "ngram_match_cpu_test.cc")
gpu_source = os.path.join(current_dir, "ngram_match_gpu_v2.cc")
gpu_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v2.cu")
gpu_v1_source = os.path.join(current_dir, "ngram_match_gpu_v1.cc")
gpu_v1_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v1.cu")
gpu_v3_source = os.path.join(current_dir, "ngram_match_gpu_v3.cc")
gpu_v3_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v3.cu")
gpu_v4_source = os.path.join(current_dir, "ngram_match_gpu_v4.cc")
gpu_v4_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v4.cu")
gpu_v5_source = os.path.join(current_dir, "ngram_match_gpu_v5.cc")
gpu_v5_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v5.cu")
gpu_v6_source = os.path.join(current_dir, "ngram_match_gpu_v6.cc")
gpu_v6_kernel_source = os.path.join(current_dir, "ngram_match_kernel_v6.cu")

paddle_include_dir = os.path.join(os.path.dirname(paddle.__file__), 'include')
compat_dir = os.path.join(paddle_include_dir, 'paddle', 'phi', 'api', 'include', 'compat')

# Load CPU custom op
custom_ops_cpu = load(
    name="ngram_match_cpu_custom_v2",
    sources=[cpu_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v2 custom op (optimized 1024-thread kernel)
custom_ops_gpu = load(
    name="ngram_match_gpu_v2_custom_v2",
    sources=[gpu_source, gpu_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v1 custom op (naive single-thread kernel)
custom_ops_gpu_v1 = load(
    name="ngram_match_gpu_v1_custom_v2",
    sources=[gpu_v1_source, gpu_v1_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v3 custom op (multi-block parallel kernel)
custom_ops_gpu_v3 = load(
    name="ngram_match_gpu_v3_custom_v2",
    sources=[gpu_v3_source, gpu_v3_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v4 custom op (v3 + ngram cached in shared memory)
custom_ops_gpu_v4 = load(
    name="ngram_match_gpu_v4_custom_v2",
    sources=[gpu_v4_source, gpu_v4_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v5 custom op (v3 + Phase 0 active-prefix early cutoff)
custom_ops_gpu_v5 = load(
    name="ngram_match_gpu_v5_custom_v2",
    sources=[gpu_v5_source, gpu_v5_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# Load GPU v6 custom op (best-of-v5 + best-of-v6)
custom_ops_gpu_v6 = load(
    name="ngram_match_gpu_v6_custom_v2",
    sources=[gpu_v6_source, gpu_v6_kernel_source],
    extra_include_paths=[compat_dir],
    extra_cxx_cflags=['/std:c++17'],
    verbose=True
)

# New API: token_ids_all + prompt_lens replace pre_ids
def ngram_match_cpu(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                    draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
                    max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_cpu.static_op_ngram_match_cpu(
        input_ids.cpu(), input_ids_len.cpu(), token_ids_all.cpu(), prompt_lens.cpu(),
        step_idx.cpu(), draft_token_num.cpu(),
        draft_tokens.cpu(), seq_lens_this_time.cpu(), seq_lens_encoder.cpu(), seq_lens_decoder.cpu(),
        max_dec_len.cpu(), max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v2(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                       draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu.static_op_ngram_match_gpu_v2(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v3(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                       draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
                       seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu_v3.static_op_ngram_match_gpu_v3(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
        seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v4(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                       draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
                       seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu_v4.static_op_ngram_match_gpu_v4(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
        seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v1(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                       draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu_v1.static_op_ngram_match_gpu_v1(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v5(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                       draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
                       seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu_v5.static_op_ngram_match_gpu_v5(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
        seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

def ngram_match_gpu_v6(input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
                       draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
                       seq_lens_encoder, seq_lens_decoder,
                       max_dec_len, max_ngram_size, max_draft_tokens):
    return custom_ops_gpu_v6.static_op_ngram_match_gpu_v6(
        input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
        draft_tokens, draft_tokens_copy, seq_lens_this_time, seq_lens_this_time_copy,
        seq_lens_encoder, seq_lens_decoder,
        max_dec_len, max_ngram_size, max_draft_tokens
    )

class NgramProposerCPU:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        return ngram_match_cpu(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV2:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        return ngram_match_gpu_v2(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV3:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num
        # Pre-allocated buffers (created on first run)
        self._draft_tokens_copy = None
        self._seq_lens_this_time_copy = None

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        import paddle

        # Lazy initialization of reusable buffers; reallocate when shape changes
        if self._draft_tokens_copy is None or list(self._draft_tokens_copy.shape) != list(draft_tokens.shape):
            self._draft_tokens_copy = paddle.zeros_like(draft_tokens)
            self._seq_lens_this_time_copy = paddle.zeros_like(seq_lens_this_time)

        return ngram_match_gpu_v3(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, self._draft_tokens_copy, seq_lens_this_time, self._seq_lens_this_time_copy,
            seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV4:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num
        self._draft_tokens_copy = None
        self._seq_lens_this_time_copy = None

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        import paddle
        if self._draft_tokens_copy is None or list(self._draft_tokens_copy.shape) != list(draft_tokens.shape):
            self._draft_tokens_copy = paddle.zeros_like(draft_tokens)
            self._seq_lens_this_time_copy = paddle.zeros_like(seq_lens_this_time)
        return ngram_match_gpu_v4(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, self._draft_tokens_copy, seq_lens_this_time, self._seq_lens_this_time_copy,
            seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV1:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        return ngram_match_gpu_v1(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV5:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num
        self._draft_tokens_copy = None
        self._seq_lens_this_time_copy = None

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        import paddle
        if self._draft_tokens_copy is None or list(self._draft_tokens_copy.shape) != list(draft_tokens.shape):
            self._draft_tokens_copy = paddle.zeros_like(draft_tokens)
            self._seq_lens_this_time_copy = paddle.zeros_like(seq_lens_this_time)
        return ngram_match_gpu_v5(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, self._draft_tokens_copy, seq_lens_this_time, self._seq_lens_this_time_copy,
            seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )

class NgramProposerGPUV6:
    def __init__(self, max_ngram_size=3, max_draft_token_num=10):
        self.max_ngram_size = max_ngram_size
        self.max_draft_token_num = max_draft_token_num
        self._draft_tokens_copy = None
        self._seq_lens_this_time_copy = None

    def run(self, input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, seq_lens_this_time, seq_lens_encoder, seq_lens_decoder, max_dec_len):
        import paddle
        if self._draft_tokens_copy is None or list(self._draft_tokens_copy.shape) != list(draft_tokens.shape):
            self._draft_tokens_copy = paddle.zeros_like(draft_tokens)
            self._seq_lens_this_time_copy = paddle.zeros_like(seq_lens_this_time)
        return ngram_match_gpu_v6(
            input_ids, input_ids_len, token_ids_all, prompt_lens, step_idx, draft_token_num,
            draft_tokens, self._draft_tokens_copy, seq_lens_this_time, self._seq_lens_this_time_copy,
            seq_lens_encoder, seq_lens_decoder,
            max_dec_len, self.max_ngram_size, self.max_draft_token_num
        )
