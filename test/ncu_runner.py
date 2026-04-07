"""
ncu_runner.py - Helper script invoked by ncu to profile a single kernel execution.

Usage:
    ncu ... python ncu_runner.py --version v1|v2|v3 --batch_size 1 --seq_len 65536 \
        --step_idx 1024 --threshold 128 --hit_type low_input

This script:
  1. Sets the threshold env var
  2. Loads the appropriate custom op (GPU v1 / v2 / v3) from ngram_match_gpu_ops
  3. Generates data matching the configuration (new API: token_ids_all + prompt_lens)
  4. Runs 1 warmup + 1 measured kernel invocation, then exits
"""
import os
import sys
import argparse
import numpy as np

# Ensure the test2 directory is in sys.path so ngram_match_gpu_ops can be imported
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)


def generate_data(batch_size, seq_len, step_idx, hit_type, max_ngram_size=3, max_draft_tokens=10):
    """Generate test data on GPU matching the requested hit pattern.
    
    New API: returns token_ids_all + prompt_lens instead of pre_ids.
    prompt_lens = zeros (no prompt offset in test data).
    """
    import paddle
    paddle.set_device('gpu')

    # token_ids_all length = max(step_idx+1, 2) (same as pre_len in old API)
    pre_len = max(step_idx + 1, 2)

    input_ids = np.random.randint(10, 1000, size=(batch_size, seq_len), dtype='int64')
    token_ids_all = np.random.randint(10, 1000, size=(batch_size, pre_len), dtype='int64')

    # The ngram to search for = last max_ngram_size of token_ids_all up to step_idx
    pattern = np.array([1001, 1002, 1003], dtype='int64')

    for b in range(batch_size):
        # Set the ngram at the tail of token_ids_all (the pattern the kernel searches for)
        ng_start = step_idx + 1 - max_ngram_size
        if ng_start >= 0 and step_idx < pre_len:
            token_ids_all[b, ng_start:step_idx + 1] = pattern[:max_ngram_size]

        if hit_type == 'high_input':
            pos = 5
            if pos + max_ngram_size + max_draft_tokens <= seq_len:
                input_ids[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]
                input_ids[b, pos + max_ngram_size:pos + max_ngram_size + max_draft_tokens] = \
                    np.arange(2001, 2001 + max_draft_tokens, dtype='int64')

        elif hit_type == 'high_pre':
            input_ids[b, :] = np.random.randint(10, 500, size=seq_len).astype('int64')
            pos = 5
            if pos + max_ngram_size + max_draft_tokens <= pre_len and pos + max_ngram_size < ng_start:
                token_ids_all[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]

        elif hit_type == 'low_input':
            pos = seq_len - max_ngram_size - max_draft_tokens - 5
            if pos > 0:
                input_ids[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]
                input_ids[b, pos + max_ngram_size:pos + max_ngram_size + max_draft_tokens] = \
                    np.arange(2001, 2001 + max_draft_tokens, dtype='int64')

        elif hit_type == 'low_pre':
            input_ids[b, :] = np.random.randint(10, 500, size=seq_len).astype('int64')
            pos = step_idx - max_ngram_size - max_draft_tokens - 5
            if pos > 0 and pos + max_ngram_size < ng_start:
                token_ids_all[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]

        elif hit_type == 'none':
            input_ids[b, :] = np.random.randint(10, 500, size=seq_len).astype('int64')

    input_ids_len = np.full((batch_size,), seq_len, dtype='int64')
    step_idx_arr = np.full((batch_size,), step_idx, dtype='int64')
    draft_token_num = np.full((batch_size,), max_draft_tokens, dtype='int32')

    t_input_ids = paddle.to_tensor(input_ids).cuda()
    t_input_ids_len = paddle.to_tensor(input_ids_len).cuda()
    t_token_ids_all = paddle.to_tensor(token_ids_all).cuda()
    t_prompt_lens = paddle.zeros((batch_size,), dtype='int64').cuda()
    t_step_idx = paddle.to_tensor(step_idx_arr).cuda()
    t_draft_token_num = paddle.to_tensor(draft_token_num).cuda()
    t_draft_tokens = paddle.zeros((batch_size, max_draft_tokens + 1), dtype='int64').cuda()
    t_seq_lens_this_time = paddle.zeros((batch_size,), dtype='int32').cuda()
    t_seq_lens_encoder = paddle.zeros((batch_size,), dtype='int32').cuda()
    t_seq_lens_decoder = paddle.ones((batch_size,), dtype='int32').cuda()
    t_max_dec_len = paddle.full((batch_size,), 1048576, dtype='int64').cuda()

    return (t_input_ids, t_input_ids_len, t_token_ids_all, t_prompt_lens,
            t_step_idx, t_draft_token_num,
            t_draft_tokens, t_seq_lens_this_time, t_seq_lens_encoder, t_seq_lens_decoder,
            t_max_dec_len)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', required=True, choices=['v1', 'v2', 'v3', 'v4', 'v5', 'v6'])
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--seq_len', type=int, default=65536)
    parser.add_argument('--step_idx', type=int, default=1024)
    parser.add_argument('--threshold', type=int, default=128)
    parser.add_argument('--hit_type', default='low_input',
                        choices=['high_input', 'high_pre', 'low_input', 'low_pre', 'none'])
    parser.add_argument('--max_ngram_size', type=int, default=3)
    parser.add_argument('--max_draft_tokens', type=int, default=10)
    args = parser.parse_args()

    os.environ['INFER_WITH_REFERENCE_TOKENUM_THRESHOLD'] = str(args.threshold)

    import paddle
    paddle.set_device('gpu')

    from ngram_match_gpu_ops import NgramProposerGPUV1, NgramProposerGPUV2, NgramProposerGPUV3, NgramProposerGPUV4, NgramProposerGPUV5, NgramProposerGPUV6

    if args.version == 'v1':
        proposer = NgramProposerGPUV1(args.max_ngram_size, args.max_draft_tokens)
    elif args.version == 'v3':
        proposer = NgramProposerGPUV3(args.max_ngram_size, args.max_draft_tokens)
    elif args.version == 'v4':
        proposer = NgramProposerGPUV4(args.max_ngram_size, args.max_draft_tokens)
    elif args.version == 'v5':
        proposer = NgramProposerGPUV5(args.max_ngram_size, args.max_draft_tokens)
    elif args.version == 'v6':
        proposer = NgramProposerGPUV6(args.max_ngram_size, args.max_draft_tokens)
    else:
        proposer = NgramProposerGPUV2(args.max_ngram_size, args.max_draft_tokens)

    data = generate_data(args.batch_size, args.seq_len, args.step_idx, args.hit_type,
                         args.max_ngram_size, args.max_draft_tokens)

    # Warmup
    proposer.run(*data)
    paddle.cuda.synchronize()

    # Measured run (ncu captures this one)
    proposer.run(*data)
    paddle.cuda.synchronize()


if __name__ == '__main__':
    main()
