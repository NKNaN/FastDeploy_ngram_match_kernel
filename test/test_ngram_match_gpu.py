import unittest
import numpy as np
import paddle
from ngram_match_gpu_ops import NgramProposerCPU, NgramProposerGPUV2, NgramProposerGPUV3

class TestNgramMatchCorrectnessGPU(unittest.TestCase):
    def setUp(self):
        self.max_ngram_size = 3
        self.max_draft_tokens = 5
        self.cpu_proposer = NgramProposerCPU(self.max_ngram_size, self.max_draft_tokens)
        self.gpu_proposer = NgramProposerGPUV2(self.max_ngram_size, self.max_draft_tokens)
        self.gpu_v3_proposer = NgramProposerGPUV3(self.max_ngram_size, self.max_draft_tokens)

    def compare_outputs(self, input_ids, input_ids_len, pre_ids, step_idx, draft_token_num):
        batch_size = len(input_ids)
        
        # Helper to pad lists and convert to tensors
        def to_tensor(data, dtype, device):
            # Pad sequences if they are lists of lists
            if isinstance(data, list) and isinstance(data[0], list):
                max_len = max(len(row) for row in data)
                padded_data = [row + [0] * (max_len - len(row)) for row in data]
                return paddle.to_tensor(padded_data, dtype=dtype, place=paddle.set_device(device))
            return paddle.to_tensor(data, dtype=dtype, place=paddle.set_device(device))
            
        t_input_ids_cpu = to_tensor(input_ids, "int64", "cpu")
        t_input_ids_len_cpu = to_tensor(input_ids_len, "int64", "cpu")
        t_pre_ids_cpu = to_tensor(pre_ids, "int64", "cpu")
        t_step_idx_cpu = to_tensor(step_idx, "int64", "cpu")
        t_draft_token_num_cpu = to_tensor(draft_token_num, "int32", "cpu")
        
        t_draft_tokens_cpu = paddle.zeros((batch_size, self.max_draft_tokens + 1), dtype="int64")
        t_seq_lens_this_time_cpu = paddle.zeros((batch_size,), dtype="int32")
        t_seq_lens_encoder_cpu = paddle.zeros((batch_size,), dtype="int32")
        t_seq_lens_decoder_cpu = paddle.ones((batch_size,), dtype="int32")
        t_max_dec_len_cpu = paddle.full((batch_size,), 1024, dtype="int64")

        # CPU
        self.cpu_proposer.run(
            t_input_ids_cpu, t_input_ids_len_cpu, t_pre_ids_cpu, t_step_idx_cpu, t_draft_token_num_cpu,
            t_draft_tokens_cpu, t_seq_lens_this_time_cpu, t_seq_lens_encoder_cpu, t_seq_lens_decoder_cpu, t_max_dec_len_cpu
        )
        
        # GPU Setup
        t_input_ids_gpu = t_input_ids_cpu.cuda()
        t_input_ids_len_gpu = t_input_ids_len_cpu.cuda()
        t_pre_ids_gpu = t_pre_ids_cpu.cuda()
        t_step_idx_gpu = t_step_idx_cpu.cuda()
        t_draft_token_num_gpu = t_draft_token_num_cpu.cuda()
        
        t_draft_tokens_gpu = paddle.zeros((batch_size, self.max_draft_tokens + 1), dtype="int64").cuda()
        t_seq_lens_this_time_gpu = paddle.zeros((batch_size,), dtype="int32").cuda()
        t_seq_lens_encoder_gpu = paddle.zeros((batch_size,), dtype="int32").cuda()
        t_seq_lens_decoder_gpu = paddle.ones((batch_size,), dtype="int32").cuda()
        t_max_dec_len_gpu = paddle.full((batch_size,), 1024, dtype="int64").cuda()

        # GPU
        self.gpu_proposer.run(
            t_input_ids_gpu, t_input_ids_len_gpu, t_pre_ids_gpu, t_step_idx_gpu, t_draft_token_num_gpu,
            t_draft_tokens_gpu, t_seq_lens_this_time_gpu, t_seq_lens_encoder_gpu, t_seq_lens_decoder_gpu, t_max_dec_len_gpu
        )
        
        np.testing.assert_array_equal(
            t_seq_lens_this_time_cpu.numpy(), t_seq_lens_this_time_gpu.numpy(), 
            err_msg="seq_lens_this_time mismatch between CPU and GPU v2"
        )
        
        np.testing.assert_array_equal(
            t_draft_tokens_cpu.numpy(), t_draft_tokens_gpu.numpy(), 
            err_msg="draft_tokens mismatch between CPU and GPU v2"
        )

        # GPU v3
        t_draft_tokens_gpu_v3 = paddle.zeros((batch_size, self.max_draft_tokens + 1), dtype="int64").cuda()
        t_seq_lens_this_time_gpu_v3 = paddle.zeros((batch_size,), dtype="int32").cuda()
        t_seq_lens_encoder_gpu_v3 = paddle.zeros((batch_size,), dtype="int32").cuda()
        t_seq_lens_decoder_gpu_v3 = paddle.ones((batch_size,), dtype="int32").cuda()
        t_max_dec_len_gpu_v3 = paddle.full((batch_size,), 1024, dtype="int64").cuda()

        self.gpu_v3_proposer.run(
            t_input_ids_gpu, t_input_ids_len_gpu, t_pre_ids_gpu, t_step_idx_gpu, t_draft_token_num_gpu,
            t_draft_tokens_gpu_v3, t_seq_lens_this_time_gpu_v3, t_seq_lens_encoder_gpu_v3, t_seq_lens_decoder_gpu_v3, t_max_dec_len_gpu_v3
        )

        np.testing.assert_array_equal(
            t_seq_lens_this_time_cpu.numpy(), t_seq_lens_this_time_gpu_v3.numpy(),
            err_msg="seq_lens_this_time mismatch between CPU and GPU v3"
        )

        np.testing.assert_array_equal(
            t_draft_tokens_cpu.numpy(), t_draft_tokens_gpu_v3.numpy(),
            err_msg="draft_tokens mismatch between CPU and GPU v3"
        )

    def test_basic_match_input(self):
        input_ids = [[1, 2, 3, 4, 1, 2, 3, 4, 5, 6], [10, 20, 30, 10, 20, 30, 40, 50]]
        input_ids_len = [10, 8]
        pre_ids = [[0, 0], [0, 0]]
        step_idx = [0, 0]
        draft_token_num = [5, 5]
        self.compare_outputs(input_ids, input_ids_len, pre_ids, step_idx, draft_token_num)

    def test_basic_match_pre(self):
        input_ids = [[1, 2, 3]]
        input_ids_len = [3]
        pre_ids = [[1, 2, 3, 4, 5, 1, 2]]
        step_idx = [7]
        draft_token_num = [5]
        self.compare_outputs(input_ids, input_ids_len, pre_ids, step_idx, draft_token_num)

    def test_no_match(self):
        input_ids = [[1, 2, 3, 4, 5]]
        input_ids_len = [5]
        pre_ids = [[0, 0]]
        step_idx = [0]
        draft_token_num = [5]
        self.compare_outputs(input_ids, input_ids_len, pre_ids, step_idx, draft_token_num)

if __name__ == '__main__':
    unittest.main()
