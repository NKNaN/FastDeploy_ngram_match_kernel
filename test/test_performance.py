import unittest
import numpy as np
import paddle
import time
import os
import contextlib
import sys
import re
import tempfile
from ngram_match_gpu_ops import NgramProposerCPU, NgramProposerGPUV2, NgramProposerGPUV3, custom_ops_cpu

def extract_timing_from_output(output, key):
    matches = re.findall(rf"{key}:\s*([0-9.]+)", output)
    if matches:
        return np.mean([float(m) for m in matches])
    return 0.0

class TestNgramMatchPerformanceGPU(unittest.TestCase):
    def setUp(self):
        self.max_ngram_size = 3
        self.max_draft_tokens = 5
        self.batch_size = 1
        self.seq_len = 1024
        self.pre_len = 0
        self.profile_dir = './ngram_profile_gpu/default'
        
        self.cpu_proposer = NgramProposerCPU(self.max_ngram_size, self.max_draft_tokens)
        self.gpu_proposer = NgramProposerGPUV2(self.max_ngram_size, self.max_draft_tokens)
        self.gpu_v3_proposer = NgramProposerGPUV3(self.max_ngram_size, self.max_draft_tokens)

    def run_performance(self):
        batch_size = self.batch_size
        seq_len = self.seq_len
        pre_len = self.pre_len
        
        # Data generation
        input_ids = np.random.randint(10, 1000, size=(batch_size, seq_len), dtype="int64")
        input_ids_len = np.full((batch_size), seq_len, dtype="int64")
        token_ids_all = np.zeros((batch_size, max(pre_len, 1)), dtype="int64")
        step_idx = np.full((batch_size), pre_len, dtype="int64")
        draft_token_num = np.full((batch_size), self.max_draft_tokens, dtype="int32")
        
        if pre_len > 0:
            token_ids_all = np.random.randint(10, 1000, size=(batch_size, pre_len), dtype="int64")
        
        # Inject matching sequences
        for i in range(batch_size):
            pattern = [1001, 1002, 1003]
            if seq_len > 10:
                input_ids[i, -3:] = pattern
                insert_idx = np.random.randint(0, seq_len - 10)
                input_ids[i, insert_idx:insert_idx+3] = pattern
                input_ids[i, insert_idx+3:insert_idx+8] = [2001, 2002, 2003, 2004, 2005]

        # Shared Tensors base
        t_input_ids = paddle.to_tensor(input_ids)
        t_input_ids_len = paddle.to_tensor(input_ids_len)
        t_token_ids_all = paddle.to_tensor(token_ids_all)
        t_prompt_lens = paddle.to_tensor(np.zeros((batch_size,), dtype="int64"))
        t_step_idx = paddle.to_tensor(step_idx)
        t_draft_token_num = paddle.to_tensor(draft_token_num)
        t_seq_lens_encoder = paddle.to_tensor(np.zeros((batch_size,), dtype="int32"))
        t_seq_lens_decoder = paddle.to_tensor(np.ones((batch_size,), dtype="int32"))
        t_max_dec_len = paddle.to_tensor(np.full((batch_size,), 1024, dtype="int64"))

        print(f"\\nEvaluating Performance (Batch: {batch_size}, seq: {seq_len}, pre: {pre_len})")
        
        num_iters = 10
        
        # All models use GPU memory initially as requested in scenario 1.
        # NgramProposerCPU.run will do the .cpu() copy internally.
        t_in_gpu = t_input_ids.cuda()
        t_len_gpu = t_input_ids_len.cuda()
        t_token_gpu = t_token_ids_all.cuda()
        t_prompt_gpu = t_prompt_lens.cuda()
        t_step_gpu = t_step_idx.cuda()
        t_draft_gpu = t_draft_token_num.cuda()
        t_enc_gpu = t_seq_lens_encoder.cuda()
        t_dec_gpu = t_seq_lens_decoder.cuda()
        t_max_gpu = t_max_dec_len.cuda()
        t_draft_tok_gpu = paddle.zeros((batch_size, self.max_draft_tokens + 1), dtype="int64").cuda()
        t_seq_this_gpu = paddle.zeros((batch_size,), dtype="int32").cuda()

        # Pure CPU memory for testing Scenario 2
        t_in_cpu = t_input_ids.cpu()
        t_len_cpu = t_input_ids_len.cpu()
        t_token_cpu = t_token_ids_all.cpu()
        t_prompt_cpu = t_prompt_lens.cpu()
        t_step_cpu = t_step_idx.cpu()
        t_draft_cpu = t_draft_token_num.cpu()
        t_enc_cpu = t_seq_lens_encoder.cpu()
        t_dec_cpu = t_seq_lens_decoder.cpu()
        t_max_cpu = t_max_dec_len.cpu()
        t_draft_tok_cpu = paddle.zeros((batch_size, self.max_draft_tokens + 1), dtype="int64").cpu()
        t_seq_this_cpu = paddle.zeros((batch_size,), dtype="int32").cpu()
        
        # Warmup
        for _ in range(3):
            self.cpu_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
            self.gpu_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
            self.gpu_v3_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
            
        paddle.device.cuda.synchronize()

        # 1. Total Execution Time  (Both receive GPU tensors)
        start_time = time.perf_counter()
        for _ in range(num_iters):
             self.cpu_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
        cpu_total_time_ms = ((time.perf_counter() - start_time) / num_iters) * 1000

        paddle.device.cuda.synchronize()
        start_time = time.perf_counter()
        for _ in range(num_iters):
             self.gpu_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
        paddle.device.cuda.synchronize()
        gpu_total_time_ms = ((time.perf_counter() - start_time) / num_iters) * 1000

        paddle.device.cuda.synchronize()
        start_time = time.perf_counter()
        for _ in range(num_iters):
             self.gpu_v3_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
        paddle.device.cuda.synchronize()
        gpu_v3_total_time_ms = ((time.perf_counter() - start_time) / num_iters) * 1000
        
        # 2. CPU Operator purely runtime vs GPU Operator purely runtime
        start_time = time.perf_counter()
        for _ in range(num_iters):
            custom_ops_cpu.static_op_ngram_match_cpu(
                t_in_cpu, t_len_cpu, t_token_cpu, t_prompt_cpu, t_step_cpu, t_draft_cpu, 
                t_draft_tok_cpu, t_seq_this_cpu, t_enc_cpu, t_dec_cpu, t_max_cpu, 
                self.max_ngram_size, self.max_draft_tokens
            )
        cpu_pure_op_time_ms = ((time.perf_counter() - start_time) / num_iters) * 1000

        # 3. Kernel Times
        sys.stdout.flush()
        saved_stdout = os.dup(1)
        temp_out = tempfile.TemporaryFile(mode='w+t')
        os.dup2(temp_out.fileno(), 1)
        
        # We can pass pure CPU tensors directly to static_op_ngram_match_cpu to measure kernel time
        custom_ops_cpu.static_op_ngram_match_cpu(
                t_in_cpu, t_len_cpu, t_token_cpu, t_prompt_cpu, t_step_cpu, t_draft_cpu, 
                t_draft_tok_cpu, t_seq_this_cpu, t_enc_cpu, t_dec_cpu, t_max_cpu, 
                self.max_ngram_size, self.max_draft_tokens
        )
        paddle.device.cuda.synchronize()
        self.gpu_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
        paddle.device.cuda.synchronize()
        self.gpu_v3_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
        paddle.device.cuda.synchronize()
        
        os.dup2(saved_stdout, 1)
        os.close(saved_stdout)
        temp_out.seek(0)
        cpp_output = temp_out.read()
        temp_out.close()
        
        cpu_kernel_us = extract_timing_from_output(cpp_output, "NGRAM_TIMING_CPU_KERNEL_US")
        gpu_kernel_us = extract_timing_from_output(cpp_output, "NGRAM_TIMING_GPU_KERNEL_US")
        gpu_v3_kernel_us = extract_timing_from_output(cpp_output, "NGRAM_TIMING_GPU_V3_KERNEL_US")

        results_str = (
            f"\\n--- Performance Results (Batch: {batch_size}, seq: {seq_len}, pre: {pre_len}) ---\\n"
            f"1. Total Execution Time (Input GPU Tensors):\\n"
            f"   - CPU Operator wrappers total time: {cpu_total_time_ms:.3f} ms\\n"
            f"   - GPU v2 Operator wrappers total time: {gpu_total_time_ms:.3f} ms\\n"
            f"   - GPU v3 Operator wrappers total time: {gpu_v3_total_time_ms:.3f} ms\\n\\n"
            f"2. CPU Operator purely runtime vs GPU Operator purely runtime:\\n"
            f"   - CPU Operator (pure execution): {cpu_pure_op_time_ms:.3f} ms\\n"
            f"   - GPU v2 Operator (total execution): {gpu_total_time_ms:.3f} ms\\n"
            f"   - GPU v3 Operator (total execution): {gpu_v3_total_time_ms:.3f} ms\\n\\n"
            f"3. Internal Kernel Execution Time:\\n"
            f"   - CPU Kernel: {cpu_kernel_us:.3f} us ({cpu_kernel_us/1000:.3f} ms)\\n"
            f"   - GPU v2 Kernel: {gpu_kernel_us:.3f} us ({gpu_kernel_us/1000:.3f} ms)\\n"
            f"   - GPU v3 Kernel: {gpu_v3_kernel_us:.3f} us ({gpu_v3_kernel_us/1000:.3f} ms)\\n"
        )
        print(results_str)
        
        os.makedirs(self.profile_dir, exist_ok=True)
        results_file = os.path.join(self.profile_dir, "performance_results.txt")
        with open(results_file, "w") as f:
            f.write(results_str)

        # Paddle Profiler for detailed GPU ops evaluation
        os.makedirs(self.profile_dir, exist_ok=True)
        with paddle.profiler.Profiler(
            targets=[paddle.profiler.ProfilerTarget.CPU, paddle.profiler.ProfilerTarget.GPU],
            scheduler=(1, 9),
            on_trace_ready=paddle.profiler.export_chrome_tracing(self.profile_dir)
        ) as prof:
            for _ in range(num_iters):
                self.gpu_proposer.run(t_in_gpu, t_len_gpu, t_token_gpu, t_prompt_gpu, t_step_gpu, t_draft_gpu, t_draft_tok_gpu, t_seq_this_gpu, t_enc_gpu, t_dec_gpu, t_max_gpu)
                paddle.device.cuda.synchronize()
                prof.step()
                
        summary_file = os.path.join(self.profile_dir, "operator_summary.txt")
        with open(summary_file, "w") as f:
            with contextlib.redirect_stdout(f):
                prof.summary(sorted_by=paddle.profiler.SortedKeys.CPUTotal, op_detail=True)

class TestNgramMatchPerformanceSmallGPU(TestNgramMatchPerformanceGPU):
    def setUp(self):
        super().setUp()
        self.batch_size = 4
        self.seq_len = 50000
        self.pre_len = 50000
        self.profile_dir = './ngram_profile_gpu/small'
        
    def test_performance(self):
        self.run_performance()

class TestNgramMatchPerformanceLargeGPU(TestNgramMatchPerformanceGPU):
    def setUp(self):
        super().setUp()
        self.batch_size = 16
        self.seq_len = 200000
        self.pre_len = 200000
        self.profile_dir = './ngram_profile_gpu/large'
        
    def test_performance(self):
        self.run_performance()

if __name__ == '__main__':
    os.environ["INFER_WITH_REFERENCE_TOKENUM_THRESHOLD"] = "2048"
    unittest.main()
