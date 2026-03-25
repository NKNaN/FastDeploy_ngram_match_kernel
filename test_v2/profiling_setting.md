## Settings
### 1. seq_len
setting: 1k, 4k, 16k, 64k, 128k, 256k  
固定 batch_size = 1; ngram 低命中; threshold 128

### 2. batch_size
setting: 1, 2, 4, 8, 16, 32  
固定 seq_len = 128k; ngram 低命中; threshold 128

### 3. ngram 
setting: 
 - 高命中: 在最大 ngram 下快速找到匹配
 - 低命中: 必须遍历多个 ngram 甚至扫描全序列
    
固定 batch_size = 1; seq_len = 64k; threshold 128

### 4. threshold
setting: 32, 64, 128, 256   
固定 batch_size = 1; seq_len = 128k; ngram 低命中

## Metrics
1. Kernel 执行时间
2. SM 占用率
3. 内存吞吐量
4. 分支效率
5. 原子操作占比

## Method
对每个实验配置，运行 10 次 kernel，取平均时间，同时用 ncu 捕获一次完整的 kernel 执行，输出详细报告。


## Plan: Ngram Match Kernel Profiling Suite
TL;DR — 为 ngram_match kernel 的 3 个实现版本（CPU baseline、单线程 naive GPU v1、1024线程优化 GPU v2）创建完整的 profiling 系统，通过 ncu 和 CUDA events 采集 5 项指标，覆盖 4 组实验配置，最终输出一张 4×5 = 20 个子图的大 PNG。

Phase 1: 实现 GPU v1（单线程 Naive Kernel）
Step 1.1 — 创建 test/ngram_match_kernel_v1.cu

将 CPU 端 find_candidate_pred_tokens 逻辑直接移植为 __global__ kernel，以 <<<1, 1>>> 启动
无 shared memory、无 atomicMin、无 cub — 纯串行 GPU 执行
用 CUDA events 计时，print NGRAM_TIMING_GPU_V1_KERNEL_US
暴露 extern "C" LaunchNgramMatchKernelV1(...) 供 .cc wrapper 调用
Step 1.2 — 创建 test/ngram_match_gpu_v1.cc

与现有 ngram_match_gpu.cc 相同模式的 PaddlePaddle custom op wrapper
注册为 PD_BUILD_STATIC_OP(ngram_match_gpu_v1)
Step 1.3 — 修改 ngram_match_gpu_ops.py

新增 GPU v1 的 JIT 编译加载、ngram_match_gpu_v1() 函数、NgramProposerGPUV1 class
现有 CPU 和 GPU v2 代码不变
Phase 2: 创建 ncu Helper Script
Step 2.1 — 创建 test/ncu_runner.py

CLI 接口：--version v1|v2, --batch_size, --seq_len, --step_idx, --threshold, --hit_type
加载对应 custom op，生成数据，执行 1 次 warmup + 1 次正式 kernel 调用后退出
目的：ncu 对此脚本做 profiling 以采集 GPU 硬件指标
Phase 3: 创建主 Profiling 脚本
Step 3.1 — 创建 test/profiling_all.py（独立脚本，统筹所有测量和绘图）

Step 3.2 — 数据生成

generate_data(batch_size, seq_len, step_idx, hit_type) → PaddlePaddle tensors
hit_type 5 种：
high_input: 在 input_ids 开头附近植入 ngram 匹配（极快找到）
high_pre: input_ids 无匹配，在 pre_ids 开头附近植入匹配
low_input: 在 input_ids 末尾植入匹配（必须扫描几乎全部序列）
low_pre: input_ids 无匹配，在 pre_ids 末尾植入匹配
none: 纯随机数据，无任何匹配
Step 3.3 — Kernel 执行时间采集

每次配置运行 10 次，重定向 C stdout（os.dup2），解析 timing 标签取均值
标签：NGRAM_TIMING_CPU_KERNEL_US / NGRAM_TIMING_GPU_V1_KERNEL_US / NGRAM_TIMING_GPU_KERNEL_US
Step 3.4 — ncu 指标采集（仅 GPU v1 和 v2）

subprocess 调用 ncu：
ncu 指标映射：
Metric	ncu metric name
SM 占用率	sm__warps_active.avg.pct_of_peak_sustained_active
内存吞吐量	dram__throughput.avg.pct_of_peak_sustained_elapsed
分支效率	smsp__sass_average_branch_targets_threads_uniform.pct
原子操作	smsp__inst_executed_op_global_atom.sum / smsp__inst_executed.sum
Step 3.5 — 四组实验配置

组	变量	取值	固定参数
1. seq_len	seq_len	1K, 4K, 16K, 64K, 128K, 256K	batch=1, low_input, threshold=128, step_idx=1024
2. batch_size	batch_size	1, 2, 4, 8, 16, 32	seq_len=128K, low_input, threshold=128, step_idx=1024
3. ngram 命中	hit_type	高命中-input, 高命中-pre, 低命中-input, 低命中-pre, 无命中	batch=1, seq_len=64K, threshold=128, step_idx=1024
4. threshold	threshold	32, 64, 128, 256	batch=1, seq_len=128K, low_input, step_idx=1024
Step 3.6 — 绘图（matplotlib + seaborn）

布局：4 行 × 5 列 = 20 个子图
每行对应一个实验组，每列对应一个 metric
第 1 列（kernel 时间）：3 组柱状图（CPU / GPU v1 / GPU v2）
第 2-5 列（SM/内存/分支/原子）：2 组柱状图（GPU v1 / GPU v2）
X 轴：该组的变量取值；Y 轴：指标值 + 单位
输出 profiling_results.png (dpi=150)
提供 --skip-ncu flag 可跳过 ncu 只测时间
涉及文件
创建：

test/ngram_match_kernel_v1.cu — 单线程 GPU kernel
test/ngram_match_gpu_v1.cc — PaddlePaddle wrapper
test/ncu_runner.py — ncu profiling helper
test/profiling_all.py — 主 profiling + 绘图脚本
修改：

ngram_match_gpu_ops.py — 新增 GPU v1 加载
参考（不修改）：

ngram_match_cpu_test.cc — CPU baseline
ngram_match_kernel.cu — GPU v2 kernel
ngram_match_gpu.cc — GPU v2 wrapper
test_performance.py — 现有性能测试参考
验证
GPU v1 正确性：对比 CPU 和 GPU v1 的输出（复用现有 test case 模式）
Timing 合理性：大输入时 GPU v1（单线程）应慢于 GPU v2（1024线程）；GPU v1 可能因 launch overhead 比 CPU 还慢
ncu 解析：先对单个配置验证 ncu CSV 输出能正确解析
图片输出：检查 profiling_results.png 包含 4×5 子图、标签可读
决策
step_idx 所有实验固定为 1024
max_ngram_size=3, max_draft_tokens=10
max_dec_len 设为足够大值（1048576）避免截断 draft tokens
实验组 3 (ngram) x 轴 5 个分类：高命中-input / 高命中-pre / 低命中-input / 低命中-pre / 无命中
threshold 通过环境变量 INFER_WITH_REFERENCE_TOKENUM_THRESHOLD 传递给所有 op
ncu 的 kernel name filter 使用正则 find_candidate 匹配两个版本的 kernel
增加 --skip-ncu 选项以支持快速仅测时间
注意事项
ncu 运行慢：约 48 次 ncu 调用（4组 × ~6设置 × 2 GPU版本），--skip-ncu 可加速调试
内存：最大配置 batch=32 × seq=128K × int64 ≈ 32MB，GPU 内存足够
threshold 环境变量：每次切换 threshold 实验设置时需更新 os.environ