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
