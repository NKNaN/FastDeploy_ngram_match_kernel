## 1. v1 / v2 / v3 计算逻辑说明

### v1（GPU v1，朴素基线）
- 实现位置：ngram_match_kernel_v1.cu
- 启动方式：单个 kernel，配置为 <<<1, 1>>>。
- 核心逻辑：
  - 先串行统计 unprocessed_batch_size。
  - 再按 batch 串行处理，每个 batch 从 ngram_size=max_ngram_size 递减搜索。
  - 搜索顺序是先 input_ids，再 token_ids_all（以 prompt_lens 为偏移取出生成 token 部分）。
  - 命中后把候选 token 复制到 draft_tokens，并更新 seq_lens_this_time。
  - 通过 threshold 做 token 分配截断。
- 特点：逻辑最直观，基本是 CPU 版本思路搬到 GPU，几乎没有并行化收益。

### v2（GPU v2，单 block 并行）
- 实现位置：ngram_match_kernel_v2.cu
- 启动方式：单个 kernel，配置为 <<<1, 1024>>>。
- 核心逻辑：
  - 仍然是 batch 维度串行推进，但每个 batch 内部的滑窗匹配由 block 内线程并行完成。
  - 借助 CUB（BlockReduce）统计 unprocessed，并用共享内存做批次内协作。
  - 同样遵循先 input_ids 后 token_ids_all 的匹配流程。
- 特点：相比 v1，利用了线程级并行做匹配，加速主要来自单 batch 内并行搜索。

### v3（GPU v3，多 block 并行 + 两阶段）
- 实现位置：ngram_match_kernel_v3.cu
- 启动方式：两个 kernel。
  - 第一阶段：count_and_find_candidate_kernel，网格为 <<<max_batch_size+1, 1024>>>。
    - block 0 用 BlockReduce 统计全局 unprocessed_batch_size。
    - block 1..N 各自负责一个 batch 并行执行候选查找（input_ids / token_ids_all）。
  - 第二阶段：truncate_candidate，<<<1, 1024>>>，统一按 threshold 做截断和写回。
    - 该阶段使用 CUB BlockScan 做前缀和（processed_batch_size / sum_token_num），用于计算每个 batch 的可分配 token 上限并完成截断。
- 当前优化点：
  - 使用 `__device__` 静态变量 d_unprocessed_batch_size_static，替代每次调用时 cudaMalloc/cudaFree。
  - 目的：降低小 workload 下的固定启动开销。
- 特点：batch 维度并行度更高，适合较大 batch 或较长序列；小 workload 仍受 kernel launch 固定开销影响。

### v4（GPU v4，v3 + ngram shared memory 缓存）
- 实现位置：ngram_match_kernel_v4.cu
- 启动方式：与 v3 相同，两个 kernel，第一阶段网格为 <<<max_batch_size+1, 1024, sizeof(int64_t)*max_ngram_size>>>（动态 shared memory）。
- 核心改动（相对 v3）：
  - `sliding_window_search` 不再接受 `ngram` 指针参数；改为接受 `ngram_sh`（`int64_t*`，指向 block 内共享内存）。
  - 每次 ngram_size 循环迭代开始时，由前 ngram_size 个线程协作将 ngram 从 global memory 写入共享内存 `ngram_sh`，然后执行 `__syncthreads()`，之后两次 `sliding_window_search` 均从共享内存读取 ngram。
  - 目的：消除多线程对同一 ngram 数据的重复 global memory 广播读取。
- 实测效果：
  - 在当前 max_ngram_size=3（24 字节）下，ngram 数据极小，首次读取后已驻留 L1 cache，shared memory 无实质收益。
  - v4 额外引入的 `__syncthreads()` 在短 kernel（<30µs）中占比不可忽略，导致部分 setting 下 v4 略慢于 v3（约 2-3x 于小 workload 场景）。
  - 在 ngram 较大（max_ngram_size≥8）或 L1 cache 容量紧张时，v4 的优化预期更显著。

### API 变更说明（相较 test 版本）
- 旧接口使用 `pre_ids`（形状 `[batch_size, pre_len]`）直接索引历史 token。
- 新接口使用 `token_ids_all`（形状 `[batch_size, max_model_len]`）+ `prompt_lens`（形状 `[batch_size]`）。
  - 实际生成 token 起始位置为 `token_ids_all[b, prompt_lens[b]:]`，即需要加上 prompt 长度偏移。
  - 在 kernel 中表现为：`cur_pre_ids = token_ids_all + batch_idx * max_model_len + prompt_lens[batch_idx]`。
- v3/v4 额外引入 `draft_tokens_copy` 和 `seq_lens_this_time_copy` 作为两阶段间的中间缓冲区（第一阶段写 copy，第二阶段从 copy 读并截断写回原张量）。

## 2. Profiling 数据生成与实验 setting

### 2.1 数据生成
实现脚本：profiling_all.py（函数 build_data）。

- 输入张量：
  - input_ids：随机 int64，形状 (batch_size, seq_len)
  - token_ids_all：随机 int64，形状 (batch_size, pre_len)，其中 pre_len=max(step_idx+1,2)
- ngram 模式：
  - 先构造 pattern = [1001, 1002, ..., 1000+max_ngram_size]
  - 在 token_ids_all 的 step_idx 对齐位置写入 pattern，作为待匹配 ngram。
- 命中类型控制（hit_type）：
  - high_input：在 input_ids 前部植入可命中 pattern 和后续 draft token。
  - high_pre：在 token_ids_all 前部植入可命中 pattern 和后续 draft token。
  - low_input：在 input_ids 尾部附近植入可命中 pattern 和后续 draft token。
  - low_pre：在 token_ids_all 尾部附近植入可命中 pattern 和后续 draft token。
  - none：不植入可命中模式（尽量无命中）。
- 张量准备：
  - CPU 张量使用 `paddle.CPUPlace()` 显式创建在 CPU 上，避免 `paddle.set_device("gpu")` 导致默认分配在 GPU。
  - GPU 张量通过 `.cuda()` 显式放置在 GPU 上。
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
- Group 5: threshold × batch（阈值提前退出交叉验证）
  - x_values: [16, 32, 64, 128, 256]
  - fixed: batch_size=128, seq_len=32768, hit_type=low_input
  - 设计意图：Group 4 使用 batch_size=8，workload 过小，threshold 变化对 v3/v4 截断阶段（truncate_candidate）的影响几乎被 kernel launch 固定开销掩盖。Group 5 将 batch_size 提高到 128，使 threshold 较小时 CPU/v1/v2 的提前退出优势（skip 大量 batch 的 find_candidate）与 v3/v4 的结构性劣势（所有 block 先跑完查找再截断）能被充分展现。

### 2.3 指标与采样方式
- Kernel time：通过 Python 级别 `time.perf_counter()` + `paddle.device.synchronize()` 采集端到端耗时（GPU 版本含 kernel launch 开销）。CPU 版本不做 GPU sync，直接计时纯 CPU 执行。
- NCU 指标（可选）：SM Occupancy / Memory Throughput / Branch Efficiency。
- warmup：每轮统计前固定 warmup 2 次。

## 3. Profiling 结果图引用

- 结果图文件：profiling_results.png
- CSV 文件：profiling_results.csv

![Profiling结果图](profiling_results.png)
