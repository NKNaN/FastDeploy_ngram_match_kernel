## 1. v1 / v2 / v3 计算逻辑说明

### v1（GPU v1，朴素基线）
- 实现位置：ngram_match_kernel_v1.cu
- 启动方式：单个 kernel，配置为 <<<1, 1>>>。
- 核心逻辑：
  - 先串行统计 unprocessed_batch_size。
  - 再按 batch 串行处理，每个 batch 从 ngram_size=max_ngram_size 递减搜索。
  - 搜索顺序是先 input_ids，再 pre_ids。
  - 命中后把候选 token 复制到 draft_tokens，并更新 seq_lens_this_time。
  - 通过 threshold 做 token 分配截断。
- 特点：逻辑最直观，基本是 CPU 版本思路搬到 GPU，几乎没有并行化收益。

### v2（GPU v2，单 block 并行）
- 实现位置：ngram_match_kernel_v2.cu
- 启动方式：单个 kernel，配置为 <<<1, 1024>>>。
- 核心逻辑：
  - 仍然是 batch 维度串行推进，但每个 batch 内部的滑窗匹配由 block 内线程并行完成。
  - 借助 CUB（BlockReduce）统计 unprocessed，并用共享内存做批次内协作。
  - 同样遵循先 input_ids 后 pre_ids 的匹配流程。
- 特点：相比 v1，利用了线程级并行做匹配，加速主要来自单 batch 内并行搜索。

### v3（GPU v3，多 block 并行 + 两阶段）
- 实现位置：ngram_match_kernel_v3.cu
- 启动方式：两个 kernel。
  - 第一阶段：count_and_find_candidate_kernel，网格为 <<<max_batch_size+1, 1024>>>。
    - block 0 用 BlockReduce 统计全局 unprocessed_batch_size。
    - block 1..N 各自负责一个 batch 并行执行候选查找（input_ids / pre_ids）。
  - 第二阶段：truncate_candidate，<<<1, 1024>>>，统一按 threshold 做截断和写回。
    - 该阶段使用 CUB BlockScan 做前缀和（processed_batch_size / sum_token_num），用于计算每个 batch 的可分配 token 上限并完成截断。
- 当前优化点：
  - 使用 `__device__` 静态变量 d_unprocessed_batch_size_static，替代每次调用时 cudaMalloc/cudaFree。
  - 目的：降低小 workload 下的固定启动开销。
- 特点：batch 维度并行度更高，适合较大 batch 或较长序列；小 workload 仍受 kernel launch 固定开销影响。

## 2. Profiling 数据生成与实验 setting

### 2.1 数据生成
实现脚本：profiling_all.py（函数 build_data）。

- 输入张量：
  - input_ids：随机 int64，形状 (batch_size, seq_len)
  - pre_ids：随机 int64，形状 (batch_size, pre_len)，其中 pre_len=max(step_idx+1,2)
- ngram 模式：
  - 先构造 pattern = [1001, 1002, ..., 1000+max_ngram_size]
  - 在 pre_ids 的 step_idx 对齐位置写入 pattern，作为待匹配 ngram。
- 命中类型控制（hit_type）：
  - high_input：在 input_ids 前部植入可命中 pattern 和后续 draft token。
  - high_pre：在 pre_ids 前部植入可命中 pattern 和后续 draft token。
  - low_input：在 input_ids 尾部附近植入可命中 pattern 和后续 draft token。
  - low_pre：在 pre_ids 尾部附近植入可命中 pattern 和后续 draft token。
  - none：不植入可命中模式（尽量无命中）。
- 张量准备：
  - CPU 和 GPU 各准备一套同构张量。
  - draft_tokens 初始化为 0，seq_lens_encoder 初始化为 0，seq_lens_decoder 初始化为 1。

### 2.2 Profiling setting
实现脚本：profiling_all.py（run_all_experiments 内 groups 配置）。

- Group 1: seq_len
  - x_values: [1024, 4096, 16384, 65536, 131072]
  - fixed: batch_size=16, threshold=512, hit_type=low_input
- Group 2: batch_size
  - x_values: [1, 8, 32, 128, 512]
  - fixed: seq_len=16384, threshold=8192, hit_type=low_input
- Group 3: ngram hit pattern
  - x_values: [high_input, high_pre, low_input, low_pre, none]
  - fixed: batch_size=16, seq_len=32768, threshold=512
- Group 4: threshold
  - x_values: [16, 32, 64, 128, 256]
  - fixed: batch_size=8, seq_len=32768, hit_type=low_input

### 2.3 指标与采样方式
- Kernel time：通过算子内部 printf 的 timing key 采集并取均值。
- NCU 指标（可选）：SM Occupancy / Memory Throughput / Branch Efficiency。
- warmup：每轮统计前固定 warmup 2 次。

## 3. Profiling 结果图引用

- 结果图文件：profiling_results.png
- CSV 文件：profiling_results.csv

![Profiling结果图](profiling_results.png)

## 4. 脚本启动方式（正确性测试 + Profiling）

### 4.1 正确性测试脚本启动
- 脚本：test_ngram_match_gpu.py
- 启动命令（在 test 目录下）：

```powershell
python .\test_ngram_match_gpu.py
```

- 说明：
  - 脚本会对比 CPU 与 GPU v2 / GPU v3 的输出一致性。
  - 主要校验 `seq_lens_this_time` 和 `draft_tokens` 两个结果张量。

### 4.2 Profiling all 脚本启动
- 脚本：profiling_all.py

- 快速运行（仅时间，不跑 NCU 指标）：

```powershell
python .\profiling_all.py --skip_ncu --num_iters 1
```

- 完整运行（包含 NCU 指标）：

```powershell
python .\profiling_all.py --num_iters 1
```

- 常用参数说明：
  - `--num_iters`：每个 setting 统计的重复次数（建议先 1 做冒烟，再提高到 3~10 稳定结果）。
  - `--skip_ncu`：跳过 NCU（SM Occupancy / Memory Throughput / Branch Efficiency 置 0）。
  - `--step_idx`：固定所有组使用的 step_idx（默认 1024）。

- 输出文件：
  - profiling_results.csv
  - profiling_results.png
