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

### v5（GPU v5，v3 + active-prefix 提前截断）
- 实现位置：ngram_match_kernel_v5.cu
- 核心优化思路：
  - 在 speculative decoding 场景下，每个活跃（active）batch 至少消耗 1 个 token（`seq_lens_this_time` 最小值为 1）。因此以活跃 batch 数作为 token 消耗的下界估算：若前 k 个 batch 的活跃前缀和（exclusive prefix sum of is_active）已达到 `threshold - 1`，则第 k 个及之后的 batch 即便能找到匹配，可分配的 draft token 数也为 0，无需参与 Phase 1（find_candidate）。
  - 将首个满足条件的 batch 下标记为 `cutoff_batch_id`，Phase 1 只启动 `cutoff_batch_id` 个 block，同时在 Phase 0 中为被跳过的 batch 完成 `seq_lens_this_time` bookkeeping。

- 双分支启动策略（host 端判断，避免无收益 D2H）：
  - 当 `threshold >= max_batch_size` 时：所有 batch 均在 token budget 之内，cutoff 永远等于 `max_batch_size`，Phase 0 毫无意义。此时**完全跳过 Phase 0**，直接以 `max_batch_size` 个 block 启动 Phase 1（与 v3 相同）。
  - 当 `threshold < max_batch_size` 时：Phase 0 先以 `<<<1, 1024>>>` 计算 `cutoff_batch_id`（利用 `cub::BlockScan` 做包含前缀和，再用 `atomicMin` 找首个超阈值位置），D2H 拷贝该标量，Phase 1 以 `<<<h_cutoff, 1024>>>` 启动——真正减少 GPU wave 数量。

- 三阶段结构：
  - **Phase 0**（仅 `threshold < max_batch_size` 时执行）：`compute_active_prefix<<<1, 1024>>>`  
    - 每个线程读取本 batch 的 `is_active`（encoder > 0 || decoder > 0）。  
    - `cub::BlockScan` 求包含前缀和，转换为排他前缀和后用 `atomicMin(&s_cutoff, tid)` 找 cutoff。  
    - 对 `tid >= s_cutoff` 的 batch 原地完成 `seq_lens_this_time` / `seq_lens_this_time_copy` bookkeeping（encoder/decoder/idle 三路分支），使 Phase 1 可以安全跳过这些 batch。  
    - 将 `s_cutoff` 写回设备内存（`d_scratch[0]`），供 D2H 拷贝。  
    - **不再计算 `unprocessed_batch_size`**（该值改由 Phase 2 内部计算，见下文）。
  - **Phase 1**：`find_candidate_kernel<<<h_cutoff or max_batch_size, 1024>>>`  
    - 与 v3 的 find_candidate 逻辑完全相同，去掉了 device-side cutoff 指针检查（block 数量本身已控制）。
  - **Phase 2**：`truncate_candidate<<<1, 1024>>>`  
    - 在函数起始增加一次 `cub::BlockReduce` 对 `seq_lens_this_time[tid] > 0` 求和，得到本次实际活跃 batch 数（`s_unprocessed`），取代之前由 Phase 0 写入设备内存的 `unprocessed_batch_size_global`。  
    - 这样 Phase 2 与 Phase 0/1 之间不再有设备内存依赖，逻辑更内聚。

- 设备内存布局简化：
  - v5 之前：`d_scratch[2]`，`[0]` = cutoff_batch_id，`[1]` = unprocessed_batch_size。
  - v5 之后：`__device__ int d_scratch`，单个标量，存储 cutoff_batch_id（仅 threshold < max_batch_size 分支使用）。

- 为何不采用 device-side cutoff check（先前中间方案）：
  - 若不做 D2H，Phase 1 仍需启动 `max_batch_size` 个 block，虽然超出 cutoff 的 block 第一行即返回，但这些 block 占用 SM warp slot 的代价与 D2H sync 的 5~15µs 相比孰优孰劣取决于 GPU wave 数量。  
  - 当 `threshold` 远小于 `max_batch_size`（如 threshold=16, batch=512）时，D2H 换取 **96.9% 的 block 数削减**，远超同步开销；当 `threshold >= max_batch_size` 时直接跳过 Phase 0，完全无 D2H。
  - 因此最终采用"host 端判断 + 必要时 D2H"的混合策略。


- 实测效果（与 v3 对比，threshold 组：batch=512, seq_len=32768）：
  | threshold | v3 (µs) | v4 (µs) | v5 (µs) | v5 vs v3 |
  |-----------|---------|---------|---------|----------|
  | 16        | 333     | 192     | **179** | -46%     |
  | 32        | 204     | 190     | **183** | -10%     |
  | 64        | 211     | 221     | **196** | -7%      |
  | 128       | 201     | 193     | 196     | ≈持平     |
  | 256       | 325     | 194     | 216     | ≈持平     |

  seq_len 组（batch=16, threshold=512 >= max_batch_size → 跳过 Phase 0）：
  | seq_len | v3 (µs) | v4 (µs) | v5 (µs) |
  |---------|---------|---------|---------|
  | 65536   | 278     | 258     | **236** |
  | 131072  | 310     | 293     | **276** |

  batch_size 组（threshold=8192 >= max_batch_size → 跳过 Phase 0）：
  | batch | v3 (µs) | v4 (µs) | v5 (µs) |
  |-------|---------|---------|---------|
  | 1     | 309     | 309     | **225** |
  | 512   | 423     | 512     | **392** |

- threshold_batch 组（batch=128, threshold=16~256 < max_batch_size → D2H 分支）：
  - threshold=16 时 v5 (286µs) 略优于 v3 (308µs)，但 threshold=64 时 v5 (355µs) 反而比 v3 (321µs) 慢约 34µs，threshold 越大退步越明显。
  - 根本原因：**D2H 是固定开销，而节省量随 threshold 线性缩小**。batch=128 时所有 batch 均 active，cutoff ≈ threshold，被取消的 block 数为 `128 - threshold`：
    | threshold | 被取消 block | 节省调度量 | D2H 固定开销 | 净结果 |
    |-----------|-------------|-----------|--------------|--------|
    | 16        | 112（87.5%）| ~20µs     | ~13-20µs     | 小幅收益 |
    | 64        | 64（50%）   | ~10µs     | ~13-20µs     | 净亏损 |
  - 盈亏平衡点约在 threshold ≈ 20~24，超过此值 D2H 开销无法被节省量覆盖。
  - **进一步分析——能否收紧分支条件（如 threshold < max_batch_size/3）**：
    - batch=128, max/3 ≈ 42：threshold=64 转入 full grid 路径，确实修复退步。
    - 但 batch=512, max/3 ≈ 170：threshold=256 也会转入 full grid，而当前 D2H 路径下 v5=216µs ＜ v3=325µs，比值规则会白白牺牲 109µs 的收益。
    - 原因在于 threshold/batch 比值无法捕捉真正的关键信息——**GPU wave 数**。batch=512 时 512 个 block 需要多个 wave，D2H 削减一半 block 确实能减少 wave 数；batch=128 时本就一个 wave，削减 block 数无效。
    - 正确的判断条件应为 `max_batch_size > one_wave_capacity`，其中 `one_wave_capacity = SM数 × max_threads_per_SM / 1024`——只有 batch 超出单 wave 容量时，削减 block 数才能减少 wave 总数，D2H 的固定开销才有可能被摊销回来。

#### 实现：`one_wave_capacity` 静态缓存查询

最终采用如下分支条件（在 `LaunchNgramMatchKernel` 内）：

```cpp
static int one_wave_capacity = []() {
    int dev = 0, sm_count = 0, tpm = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&tpm, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    return sm_count * tpm / 1024;
}();

if (tokennum_threshold >= (int)max_batch_size
    || (int)max_batch_size <= one_wave_capacity) {
    // 直接跳过 Phase 0，启动完整 grid
} else {
    // Phase 0 + D2H + 削减 grid
}
```

- **`static` lambda 缓存**：`cudaDeviceGetAttribute` 在整个进程生命周期内只执行一次，消除热路径上的重复设备属性查询开销。
- **第二个条件 `max_batch_size <= one_wave_capacity`**：当整批请求在一个 GPU wave 内即可完成时，Phase 0 的 D2H 无论如何都不会减少 wave 数，直接跳过；本测试环境（A100 80-SM，tpm=2048）`one_wave_capacity = 80 × 2048 / 1024 = 160`，因此 batch ≤ 160 时始终走 full-grid 路径，修复了 threshold_batch 组 batch=128 时的退步。
- **查询位置选择**：设备属性查询在 C++ 层（CUDA kernel launcher）完成，而非 Python `__init__`，原因是 PaddlePaddle Python 端的 `get_device_properties` 对象不暴露 `max_threads_per_multi_processor` 字段，且在 C++ 中用 `static` 实现零运行时开销更为自然。
- 当前策略在大 batch（>one_wave_capacity）场景下对收益显著的 threshold 区间保留 D2H 优化；小 batch 场景（batch ≤ one_wave_capacity）下直接跳过，避免 D2H 固定开销成为退步来源。小 batch 下 GPU 所有版本均慢于 CPU 串行早退出，是架构本质差异，无法通过调整分支阈值消除。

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
