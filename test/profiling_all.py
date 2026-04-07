"""
Comprehensive profiling script for ngram_match kernel.

Outputs:
- profiling_results.png (4x4 subplots: 4 experiment groups x 4 metrics)
- profiling_results.csv (raw aggregated metrics)

Metrics:
1. Kernel execution time (us): CPU baseline vs GPU v1 vs GPU v2 vs GPU v3 vs GPU v4 vs GPU v5 vs GPU v6
2. SM occupancy (%): GPU v1 vs GPU v2 vs GPU v3 vs GPU v4 vs GPU v5 vs GPU v6
3. Memory throughput (% peak): GPU v1 vs GPU v2 vs GPU v3 vs GPU v4 vs GPU v5 vs GPU v6
4. Branch efficiency (%): GPU v1 vs GPU v2 vs GPU v3 vs GPU v4 vs GPU v5 vs GPU v6

Note: Only kernel execution time is compared against CPU baseline.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import numpy as np


# Ensure this directory is importable.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)


def extract_timing_us(output: str, key: str) -> List[float]:
    matches = re.findall(rf"{re.escape(key)}:\s*([0-9.]+)", output)
    return [float(m) for m in matches]


def safe_float(text: str) -> float:
    s = text.strip().replace(",", "")
    if s.endswith("%"):
        s = s[:-1]
    try:
        return float(s)
    except Exception:
        return 0.0


def build_data(batch_size: int,
               seq_len: int,
               step_idx: int,
               hit_type: str,
               max_ngram_size: int,
               max_draft_tokens: int):
    import paddle

    pre_len = max(step_idx + 1, 2)

    input_ids = np.random.randint(10, 1000, size=(batch_size, seq_len), dtype="int64")
    token_ids_all = np.random.randint(10, 1000, size=(batch_size, pre_len), dtype="int64")
    pattern = np.arange(1001, 1001 + max_ngram_size, dtype="int64")

    for b in range(batch_size):
        ng_start = step_idx + 1 - max_ngram_size
        if ng_start >= 0 and step_idx < pre_len:
            token_ids_all[b, ng_start:step_idx + 1] = pattern[:max_ngram_size]

        if hit_type == "high_input":
            pos = 5
            if pos + max_ngram_size + max_draft_tokens <= seq_len:
                input_ids[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]
                input_ids[b, pos + max_ngram_size:pos + max_ngram_size + max_draft_tokens] = np.arange(
                    2001, 2001 + max_draft_tokens, dtype="int64"
                )

        elif hit_type == "high_pre":
            input_ids[b, :] = np.random.randint(10, 500, size=seq_len).astype("int64")
            pos = 5
            if pos + max_ngram_size + max_draft_tokens <= pre_len and pos + max_ngram_size + max_draft_tokens <= ng_start:
                token_ids_all[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]
                token_ids_all[b, pos + max_ngram_size:pos + max_ngram_size + max_draft_tokens] = np.arange(
                    2001, 2001 + max_draft_tokens, dtype="int64"
                )

        elif hit_type == "low_input":
            pos = seq_len - max_ngram_size - max_draft_tokens - 5
            if pos > 0:
                input_ids[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]
                input_ids[b, pos + max_ngram_size:pos + max_ngram_size + max_draft_tokens] = np.arange(
                    2001, 2001 + max_draft_tokens, dtype="int64"
                )

        elif hit_type == "low_pre":
            input_ids[b, :] = np.random.randint(10, 500, size=seq_len).astype("int64")
            pos = step_idx - max_ngram_size - max_draft_tokens - 5
            if pos > 0 and pos + max_ngram_size + max_draft_tokens <= ng_start:
                token_ids_all[b, pos:pos + max_ngram_size] = pattern[:max_ngram_size]
                token_ids_all[b, pos + max_ngram_size:pos + max_ngram_size + max_draft_tokens] = np.arange(
                    2001, 2001 + max_draft_tokens, dtype="int64"
                )

        elif hit_type == "none":
            input_ids[b, :] = np.random.randint(10, 500, size=seq_len).astype("int64")

    input_ids_len = np.full((batch_size,), seq_len, dtype="int64")
    step_idx_arr = np.full((batch_size,), step_idx, dtype="int64")
    draft_token_num = np.full((batch_size,), max_draft_tokens, dtype="int32")

    # CPU tensors (explicitly on CPU to avoid measuring GPU->CPU transfer)
    cpu_place = paddle.CPUPlace()
    t_input_ids_cpu = paddle.to_tensor(input_ids, place=cpu_place)
    t_input_ids_len_cpu = paddle.to_tensor(input_ids_len, place=cpu_place)
    t_token_ids_all_cpu = paddle.to_tensor(token_ids_all, place=cpu_place)
    t_prompt_lens_cpu = paddle.zeros((batch_size,), dtype="int64").cpu()
    t_step_idx_cpu = paddle.to_tensor(step_idx_arr, place=cpu_place)
    t_draft_token_num_cpu = paddle.to_tensor(draft_token_num, place=cpu_place)
    t_draft_tokens_cpu = paddle.zeros((batch_size, max_draft_tokens + 1), dtype="int64").cpu()
    t_seq_lens_this_time_cpu = paddle.zeros((batch_size,), dtype="int32").cpu()
    t_seq_lens_encoder_cpu = paddle.zeros((batch_size,), dtype="int32").cpu()
    t_seq_lens_decoder_cpu = paddle.ones((batch_size,), dtype="int32").cpu()
    t_max_dec_len_cpu = paddle.full((batch_size,), 1048576, dtype="int64").cpu()

    # GPU tensors
    t_input_ids_gpu = paddle.to_tensor(input_ids).cuda()
    t_input_ids_len_gpu = paddle.to_tensor(input_ids_len).cuda()
    t_token_ids_all_gpu = paddle.to_tensor(token_ids_all).cuda()
    t_prompt_lens_gpu = paddle.zeros((batch_size,), dtype="int64").cuda()
    t_step_idx_gpu = paddle.to_tensor(step_idx_arr).cuda()
    t_draft_token_num_gpu = paddle.to_tensor(draft_token_num).cuda()
    t_draft_tokens_gpu = paddle.zeros((batch_size, max_draft_tokens + 1), dtype="int64").cuda()
    t_seq_lens_this_time_gpu = paddle.zeros((batch_size,), dtype="int32").cuda()
    t_seq_lens_encoder_gpu = paddle.zeros((batch_size,), dtype="int32").cuda()
    t_seq_lens_decoder_gpu = paddle.ones((batch_size,), dtype="int32").cuda()
    t_max_dec_len_gpu = paddle.full((batch_size,), 1048576, dtype="int64").cuda()

    cpu_tensors = (
        t_input_ids_cpu,
        t_input_ids_len_cpu,
        t_token_ids_all_cpu,
        t_prompt_lens_cpu,
        t_step_idx_cpu,
        t_draft_token_num_cpu,
        t_draft_tokens_cpu,
        t_seq_lens_this_time_cpu,
        t_seq_lens_encoder_cpu,
        t_seq_lens_decoder_cpu,
        t_max_dec_len_cpu,
    )

    gpu_tensors = (
        t_input_ids_gpu,
        t_input_ids_len_gpu,
        t_token_ids_all_gpu,
        t_prompt_lens_gpu,
        t_step_idx_gpu,
        t_draft_token_num_gpu,
        t_draft_tokens_gpu,
        t_seq_lens_this_time_gpu,
        t_seq_lens_encoder_gpu,
        t_seq_lens_decoder_gpu,
        t_max_dec_len_gpu,
    )

    return cpu_tensors, gpu_tensors


def _timed_run_gpu(proposer, tensors) -> float:
    """Run a GPU proposer with Python-level timing (us). Syncs GPU before and after."""
    import paddle
    paddle.device.synchronize()
    t0 = time.perf_counter()
    proposer.run(*tensors)
    paddle.device.synchronize()
    return (time.perf_counter() - t0) * 1e6


def _timed_run_cpu(proposer, tensors) -> float:
    """Run a CPU proposer with Python-level timing (us). No GPU sync needed."""
    t0 = time.perf_counter()
    proposer.run(*tensors)
    return (time.perf_counter() - t0) * 1e6


def collect_kernel_time_us(cpu_proposer,
                           gpu_v1_proposer,
                           gpu_v2_proposer,
                           gpu_v3_proposer,
                           gpu_v4_proposer,
                           gpu_v5_proposer,
                           gpu_v6_proposer,
                           cpu_tensors,
                           gpu_tensors,
                           num_iters: int) -> Dict[str, float]:
    import paddle

    # Warmup
    for _ in range(2):
        cpu_proposer.run(*cpu_tensors)
        gpu_v1_proposer.run(*gpu_tensors)
        gpu_v2_proposer.run(*gpu_tensors)
        gpu_v3_proposer.run(*gpu_tensors)
        gpu_v4_proposer.run(*gpu_tensors)
        gpu_v5_proposer.run(*gpu_tensors)
        gpu_v6_proposer.run(*gpu_tensors)
    paddle.device.synchronize()

    cpu_vals: List[float] = []
    v1_vals: List[float] = []
    v2_vals: List[float] = []
    v3_vals: List[float] = []
    v4_vals: List[float] = []
    v5_vals: List[float] = []
    v6_vals: List[float] = []

    for _ in range(num_iters):
        cpu_vals.append(_timed_run_cpu(cpu_proposer, cpu_tensors))
        v1_vals.append(_timed_run_gpu(gpu_v1_proposer, gpu_tensors))
        v2_vals.append(_timed_run_gpu(gpu_v2_proposer, gpu_tensors))
        v3_vals.append(_timed_run_gpu(gpu_v3_proposer, gpu_tensors))
        v4_vals.append(_timed_run_gpu(gpu_v4_proposer, gpu_tensors))
        v5_vals.append(_timed_run_gpu(gpu_v5_proposer, gpu_tensors))
        v6_vals.append(_timed_run_gpu(gpu_v6_proposer, gpu_tensors))

    return {
        "kernel_time_cpu_us": float(np.mean(cpu_vals)) if cpu_vals else 0.0,
        "kernel_time_gpu_v1_us": float(np.mean(v1_vals)) if v1_vals else 0.0,
        "kernel_time_gpu_v2_us": float(np.mean(v2_vals)) if v2_vals else 0.0,
        "kernel_time_gpu_v3_us": float(np.mean(v3_vals)) if v3_vals else 0.0,
        "kernel_time_gpu_v4_us": float(np.mean(v4_vals)) if v4_vals else 0.0,
        "kernel_time_gpu_v5_us": float(np.mean(v5_vals)) if v5_vals else 0.0,
        "kernel_time_gpu_v6_us": float(np.mean(v6_vals)) if v6_vals else 0.0,
    }


def parse_ncu_csv_output(output: str, kernel_filter: str = "find_candidate") -> Dict[str, float]:
    lines = [ln for ln in output.splitlines() if ln.strip()]
    if not lines:
        return {}

    # Find header row that contains both Metric Name and Metric Value.
    header_idx = -1
    header_cols: List[str] = []
    for i, ln in enumerate(lines):
        if "Metric Name" in ln and "Metric Value" in ln:
            header_idx = i
            header_cols = next(csv.reader([ln]))
            break

    if header_idx < 0:
        return {}

    try:
        metric_name_idx = header_cols.index("Metric Name")
        metric_value_idx = header_cols.index("Metric Value")
        kernel_name_idx = header_cols.index("Kernel Name") if "Kernel Name" in header_cols else -1
    except ValueError:
        return {}

    metrics: Dict[str, float] = {}
    for ln in lines[header_idx + 1:]:
        row = next(csv.reader([ln]))
        if len(row) <= max(metric_name_idx, metric_value_idx):
            continue
        # Filter to only the target kernel rows.
        if kernel_name_idx >= 0 and len(row) > kernel_name_idx:
            if kernel_filter and kernel_filter not in row[kernel_name_idx]:
                continue
        metric_name = row[metric_name_idx].strip()
        metric_value = safe_float(row[metric_value_idx])
        if metric_name:
            metrics[metric_name] = metric_value

    return metrics


def collect_ncu_metrics(version: str,
                        batch_size: int,
                        seq_len: int,
                        step_idx: int,
                        threshold: int,
                        hit_type: str,
                        max_ngram_size: int,
                        max_draft_tokens: int) -> Dict[str, float]:
    metrics_to_collect = [
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "dram__throughput.avg.pct_of_peak_sustained_elapsed",
        "smsp__sass_average_branch_targets_threads_uniform.pct",
    ]

    cmd = [
        "ncu",
        "--csv",
        "-f",
        "--target-processes", "all",
        "--metrics",
        ",".join(metrics_to_collect),
        sys.executable,
        os.path.join(CURRENT_DIR, "ncu_runner.py"),
        "--version",
        version,
        "--batch_size",
        str(batch_size),
        "--seq_len",
        str(seq_len),
        "--step_idx",
        str(step_idx),
        "--threshold",
        str(threshold),
        "--hit_type",
        hit_type,
        "--max_ngram_size",
        str(max_ngram_size),
        "--max_draft_tokens",
        str(max_draft_tokens),
    ]

    if sys.platform == "win32":
        cmd = ["cmd", "/c"] + cmd

    print(f"      [ncu] {version} batch={batch_size} seq={seq_len} ...", end=" ", flush=True)
    ncu_start = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT (>300s)")
        return {
            "sm_occupancy_pct": 0.0,
            "memory_throughput_pct": 0.0,
            "branch_efficiency_pct": 0.0,
        }
    ncu_elapsed = time.perf_counter() - ncu_start
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")

    # ncu may return non-zero exit code on Windows even when profiling succeeds
    # (e.g. due to informational warnings). Always try to parse CSV first.
    raw = parse_ncu_csv_output(output)

    if not raw and proc.returncode != 0:
        print(f"FAILED ({ncu_elapsed:.1f}s, rc={proc.returncode})")
        return {
            "sm_occupancy_pct": 0.0,
            "memory_throughput_pct": 0.0,
            "branch_efficiency_pct": 0.0,
        }
    print(f"OK ({ncu_elapsed:.1f}s)")

    return {
        "sm_occupancy_pct": raw.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0.0),
        "memory_throughput_pct": raw.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0.0),
        "branch_efficiency_pct": raw.get("smsp__sass_average_branch_targets_threads_uniform.pct", 0.0),
    }


def run_single_setting(cpu_proposer,
                       gpu_v1_proposer,
                       gpu_v2_proposer,
                       gpu_v3_proposer,
                       gpu_v4_proposer,
                       gpu_v5_proposer,
                       gpu_v6_proposer,
                       batch_size: int,
                       seq_len: int,
                       step_idx: int,
                       threshold: int,
                       hit_type: str,
                       max_ngram_size: int,
                       max_draft_tokens: int,
                       num_iters: int,
                       skip_ncu: bool) -> Dict[str, float]:
    os.environ["INFER_WITH_REFERENCE_TOKENUM_THRESHOLD"] = str(threshold)

    cpu_tensors, gpu_tensors = build_data(
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    result = collect_kernel_time_us(
        cpu_proposer=cpu_proposer,
        gpu_v1_proposer=gpu_v1_proposer,
        gpu_v2_proposer=gpu_v2_proposer,
        gpu_v3_proposer=gpu_v3_proposer,
        gpu_v4_proposer=gpu_v4_proposer,
        gpu_v5_proposer=gpu_v5_proposer,
        gpu_v6_proposer=gpu_v6_proposer,
        cpu_tensors=cpu_tensors,
        gpu_tensors=gpu_tensors,
        num_iters=num_iters,
    )

    if skip_ncu:
        result.update({
            "sm_occupancy_gpu_v1_pct": 0.0,
            "sm_occupancy_gpu_v2_pct": 0.0,
            "sm_occupancy_gpu_v3_pct": 0.0,
            "sm_occupancy_gpu_v4_pct": 0.0,
            "sm_occupancy_gpu_v5_pct": 0.0,
            "sm_occupancy_gpu_v6_pct": 0.0,
            "memory_throughput_gpu_v1_pct": 0.0,
            "memory_throughput_gpu_v2_pct": 0.0,
            "memory_throughput_gpu_v3_pct": 0.0,
            "memory_throughput_gpu_v4_pct": 0.0,
            "memory_throughput_gpu_v5_pct": 0.0,
            "memory_throughput_gpu_v6_pct": 0.0,
            "branch_efficiency_gpu_v1_pct": 0.0,
            "branch_efficiency_gpu_v2_pct": 0.0,
            "branch_efficiency_gpu_v3_pct": 0.0,
            "branch_efficiency_gpu_v4_pct": 0.0,
            "branch_efficiency_gpu_v5_pct": 0.0,
            "branch_efficiency_gpu_v6_pct": 0.0,
        })
        return result

    v1 = collect_ncu_metrics(
        version="v1",
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        threshold=threshold,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    v2 = collect_ncu_metrics(
        version="v2",
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        threshold=threshold,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    v3 = collect_ncu_metrics(
        version="v3",
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        threshold=threshold,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    v4 = collect_ncu_metrics(
        version="v4",
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        threshold=threshold,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    v5 = collect_ncu_metrics(
        version="v5",
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        threshold=threshold,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    v6 = collect_ncu_metrics(
        version="v6",
        batch_size=batch_size,
        seq_len=seq_len,
        step_idx=step_idx,
        threshold=threshold,
        hit_type=hit_type,
        max_ngram_size=max_ngram_size,
        max_draft_tokens=max_draft_tokens,
    )

    result.update({
        "sm_occupancy_gpu_v1_pct": v1["sm_occupancy_pct"],
        "sm_occupancy_gpu_v2_pct": v2["sm_occupancy_pct"],
        "sm_occupancy_gpu_v3_pct": v3["sm_occupancy_pct"],
        "sm_occupancy_gpu_v4_pct": v4["sm_occupancy_pct"],
        "sm_occupancy_gpu_v5_pct": v5["sm_occupancy_pct"],
        "sm_occupancy_gpu_v6_pct": v6["sm_occupancy_pct"],
        "memory_throughput_gpu_v1_pct": v1["memory_throughput_pct"],
        "memory_throughput_gpu_v2_pct": v2["memory_throughput_pct"],
        "memory_throughput_gpu_v3_pct": v3["memory_throughput_pct"],
        "memory_throughput_gpu_v4_pct": v4["memory_throughput_pct"],
        "memory_throughput_gpu_v5_pct": v5["memory_throughput_pct"],
        "memory_throughput_gpu_v6_pct": v6["memory_throughput_pct"],
        "branch_efficiency_gpu_v1_pct": v1["branch_efficiency_pct"],
        "branch_efficiency_gpu_v2_pct": v2["branch_efficiency_pct"],
        "branch_efficiency_gpu_v3_pct": v3["branch_efficiency_pct"],
        "branch_efficiency_gpu_v4_pct": v4["branch_efficiency_pct"],
        "branch_efficiency_gpu_v5_pct": v5["branch_efficiency_pct"],
        "branch_efficiency_gpu_v6_pct": v6["branch_efficiency_pct"],
    })

    return result


def run_all_experiments(num_iters: int,
                        step_idx: int,
                        max_ngram_size: int,
                        max_draft_tokens: int,
                        skip_ncu: bool) -> Dict[str, Dict[str, Dict[str, float]]]:
    import paddle
    from ngram_match_gpu_ops import NgramProposerCPU, NgramProposerGPUV2, NgramProposerGPUV1, NgramProposerGPUV3, NgramProposerGPUV4, NgramProposerGPUV5, NgramProposerGPUV6

    paddle.set_device("gpu")
    cpu_proposer = NgramProposerCPU(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)
    gpu_v1_proposer = NgramProposerGPUV1(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)
    gpu_v2_proposer = NgramProposerGPUV2(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)
    gpu_v3_proposer = NgramProposerGPUV3(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)
    gpu_v4_proposer = NgramProposerGPUV4(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)
    gpu_v5_proposer = NgramProposerGPUV5(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)
    gpu_v6_proposer = NgramProposerGPUV6(max_ngram_size=max_ngram_size, max_draft_token_num=max_draft_tokens)

    groups = {
        "seq_len": {
            "x_values": [1024, 4096, 16384, 65536, 131072],
            "fixed": {"batch_size": 16, "threshold": 512, "hit_type": "low_input"},
        },
        "batch_size": {
            "x_values": [1, 8, 32, 128, 512],
            "fixed": {"seq_len": 16384, "threshold": 8192, "hit_type": "low_input"},
        },
        "ngram": {
            "x_values": ["high_input", "high_pre", "low_input", "low_pre", "none"],
            "fixed": {"batch_size": 16, "seq_len": 32768, "threshold": 512},
        },
        "threshold": {
            "x_values": [16, 32, 64, 128, 256],
            "fixed": {"batch_size": 8, "seq_len": 32768, "hit_type": "low_input"},
        },
        "threshold_batch": {
            "x_values": [16, 32, 64, 128, 256],
            "fixed": {"batch_size": 128, "seq_len": 32768, "hit_type": "low_input"},
        },
    }

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for group_name, group_cfg in groups.items():
        all_results[group_name] = {}
        print(f"\\n[Group] {group_name}")

        for x in group_cfg["x_values"]:
            cfg = dict(group_cfg["fixed"])
            if group_name == "seq_len":
                cfg["seq_len"] = int(x)
            elif group_name == "batch_size":
                cfg["batch_size"] = int(x)
            elif group_name == "ngram":
                cfg["hit_type"] = str(x)
            elif group_name in ("threshold", "threshold_batch"):
                cfg["threshold"] = int(x)

            print(
                f"  - setting={x}, batch={cfg.get('batch_size')}, seq={cfg.get('seq_len')}, "
                f"hit={cfg.get('hit_type')}, threshold={cfg.get('threshold')}"
            )

            st = time.perf_counter()
            metrics = run_single_setting(
                cpu_proposer=cpu_proposer,
                gpu_v1_proposer=gpu_v1_proposer,
                gpu_v2_proposer=gpu_v2_proposer,
                gpu_v3_proposer=gpu_v3_proposer,
                gpu_v4_proposer=gpu_v4_proposer,
                gpu_v5_proposer=gpu_v5_proposer,
                gpu_v6_proposer=gpu_v6_proposer,
                batch_size=cfg["batch_size"],
                seq_len=cfg["seq_len"],
                step_idx=step_idx,
                threshold=cfg["threshold"],
                hit_type=cfg["hit_type"],
                max_ngram_size=max_ngram_size,
                max_draft_tokens=max_draft_tokens,
                num_iters=num_iters,
                skip_ncu=skip_ncu,
            )
            ed = time.perf_counter()
            print(f"    collected in {ed - st:.2f}s")

            all_results[group_name][str(x)] = metrics

    return all_results


def save_csv(results: Dict[str, Dict[str, Dict[str, float]]], out_csv: str) -> None:
    rows: List[Dict[str, str]] = []

    for group_name, group_vals in results.items():
        for x_label, met in group_vals.items():
            row = {"group": group_name, "setting": x_label}
            for k, v in met.items():
                row[k] = f"{v:.6f}"
            rows.append(row)

    fieldnames = [
        "group",
        "setting",
        "kernel_time_cpu_us",
        "kernel_time_gpu_v1_us",
        "kernel_time_gpu_v2_us",
        "kernel_time_gpu_v3_us",
        "kernel_time_gpu_v4_us",
        "kernel_time_gpu_v5_us",
        "kernel_time_gpu_v6_us",
        "sm_occupancy_gpu_v1_pct",
        "sm_occupancy_gpu_v2_pct",
        "sm_occupancy_gpu_v3_pct",
        "sm_occupancy_gpu_v4_pct",
        "sm_occupancy_gpu_v5_pct",
        "sm_occupancy_gpu_v6_pct",
        "memory_throughput_gpu_v1_pct",
        "memory_throughput_gpu_v2_pct",
        "memory_throughput_gpu_v3_pct",
        "memory_throughput_gpu_v4_pct",
        "memory_throughput_gpu_v5_pct",
        "memory_throughput_gpu_v6_pct",
        "branch_efficiency_gpu_v1_pct",
        "branch_efficiency_gpu_v2_pct",
        "branch_efficiency_gpu_v3_pct",
        "branch_efficiency_gpu_v4_pct",
        "branch_efficiency_gpu_v5_pct",
        "branch_efficiency_gpu_v6_pct",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def add_grouped_bars(ax,
                     labels: List[str],
                     ys_a: List[float],
                     ys_b: List[float],
                     ys_c: List[float] = None,
                     ys_d: List[float] = None,
                     ys_e: List[float] = None,
                     ys_f: List[float] = None,
                     ys_g: List[float] = None,
                     legend_a: str = "A",
                     legend_b: str = "B",
                     legend_c: str = "C",
                     legend_d: str = "D",
                     legend_e: str = "E",
                     legend_f: str = "F",
                     legend_g: str = "G",
                     ylabel: str = "") -> None:
    x = np.arange(len(labels))
    n = 2 + (1 if ys_c is not None else 0) + (1 if ys_d is not None else 0) + (1 if ys_e is not None else 0) + (1 if ys_f is not None else 0) + (1 if ys_g is not None else 0)
    width = 0.8 / n
    offset = -width * (n - 1) / 2

    ax.bar(x + offset, ys_a, width=width, label=legend_a)
    ax.bar(x + offset + width, ys_b, width=width, label=legend_b)
    if ys_c is not None:
        ax.bar(x + offset + 2 * width, ys_c, width=width, label=legend_c)
    if ys_d is not None:
        ax.bar(x + offset + 3 * width, ys_d, width=width, label=legend_d)
    if ys_e is not None:
        ax.bar(x + offset + 4 * width, ys_e, width=width, label=legend_e)
    if ys_f is not None:
        ax.bar(x + offset + 5 * width, ys_f, width=width, label=legend_f)
    if ys_g is not None:
        ax.bar(x + offset + 6 * width, ys_g, width=width, label=legend_g)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0), borderaxespad=0)


def plot_results(results: Dict[str, Dict[str, Dict[str, float]]], out_png: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")

    group_display_order = ["seq_len", "batch_size", "ngram", "threshold", "threshold_batch"]
    group_titles = {
        "seq_len": "Group 1: seq_len",
        "batch_size": "Group 2: batch_size",
        "ngram": "Group 3: ngram hit pattern",
        "threshold": "Group 4: threshold (batch=8)",
        "threshold_batch": "Group 5: threshold (batch=128)",
    }

    fig, axes = plt.subplots(5, 4, figsize=(24, 22), constrained_layout=True)

    for row_idx, group_name in enumerate(group_display_order):
        settings = list(results[group_name].keys())
        if group_name == "ngram":
            settings = ["high_input", "high_pre", "low_input", "low_pre", "none"]

        vals = [results[group_name][k] for k in settings]

        # 1. Kernel time (CPU + GPU v1 + GPU v2 + GPU v3 + GPU v4 + GPU v5 + GPU v6)
        ax = axes[row_idx, 0]
        add_grouped_bars(
            ax,
            labels=settings,
            ys_a=[v["kernel_time_cpu_us"] for v in vals],
            ys_b=[v["kernel_time_gpu_v1_us"] for v in vals],
            ys_c=[v["kernel_time_gpu_v2_us"] for v in vals],
            ys_d=[v["kernel_time_gpu_v3_us"] for v in vals],
            ys_e=[v["kernel_time_gpu_v4_us"] for v in vals],
            ys_f=[v["kernel_time_gpu_v5_us"] for v in vals],
            ys_g=[v["kernel_time_gpu_v6_us"] for v in vals],
            legend_a="CPU",
            legend_b="GPU v1",
            legend_c="GPU v2",
            legend_d="GPU v3",
            legend_e="GPU v4",
            legend_f="GPU v5",
            legend_g="GPU v6",
            ylabel="Kernel Time (us, log scale)",
        )
        ax.set_yscale('log')
        ax.set_title(f"{group_titles[group_name]} - Kernel Time (log scale)")

        # 2. SM occupancy
        ax = axes[row_idx, 1]
        add_grouped_bars(
            ax,
            labels=settings,
            ys_a=[v["sm_occupancy_gpu_v1_pct"] for v in vals],
            ys_b=[v["sm_occupancy_gpu_v2_pct"] for v in vals],
            ys_c=[v["sm_occupancy_gpu_v3_pct"] for v in vals],
            ys_d=[v["sm_occupancy_gpu_v4_pct"] for v in vals],
            ys_e=[v["sm_occupancy_gpu_v5_pct"] for v in vals],
            ys_f=[v["sm_occupancy_gpu_v6_pct"] for v in vals],
            legend_a="GPU v1",
            legend_b="GPU v2",
            legend_c="GPU v3",
            legend_d="GPU v4",
            legend_e="GPU v5",
            legend_f="GPU v6",
            ylabel="SM Occupancy (%)",
        )
        ax.set_title(f"{group_titles[group_name]} - SM Occupancy")

        # 3. Memory throughput
        ax = axes[row_idx, 2]
        add_grouped_bars(
            ax,
            labels=settings,
            ys_a=[v["memory_throughput_gpu_v1_pct"] for v in vals],
            ys_b=[v["memory_throughput_gpu_v2_pct"] for v in vals],
            ys_c=[v["memory_throughput_gpu_v3_pct"] for v in vals],
            ys_d=[v["memory_throughput_gpu_v4_pct"] for v in vals],
            ys_e=[v["memory_throughput_gpu_v5_pct"] for v in vals],
            ys_f=[v["memory_throughput_gpu_v6_pct"] for v in vals],
            legend_a="GPU v1",
            legend_b="GPU v2",
            legend_c="GPU v3",
            legend_d="GPU v4",
            legend_e="GPU v5",
            legend_f="GPU v6",
            ylabel="Memory Throughput (% peak)",
        )
        ax.set_title(f"{group_titles[group_name]} - Memory Throughput")

        # 4. Branch efficiency
        ax = axes[row_idx, 3]
        add_grouped_bars(
            ax,
            labels=settings,
            ys_a=[v["branch_efficiency_gpu_v1_pct"] for v in vals],
            ys_b=[v["branch_efficiency_gpu_v2_pct"] for v in vals],
            ys_c=[v["branch_efficiency_gpu_v3_pct"] for v in vals],
            ys_d=[v["branch_efficiency_gpu_v4_pct"] for v in vals],
            ys_e=[v["branch_efficiency_gpu_v5_pct"] for v in vals],
            ys_f=[v["branch_efficiency_gpu_v6_pct"] for v in vals],
            legend_a="GPU v1",
            legend_b="GPU v2",
            legend_c="GPU v3",
            legend_d="GPU v4",
            legend_e="GPU v5",
            legend_f="GPU v6",
            ylabel="Branch Efficiency (%)",
        )
        ax.set_title(f"{group_titles[group_name]} - Branch Efficiency")

    fig.suptitle("Ngram Match Profiling: CPU Baseline vs GPU v1/v2/v3/v4/v5/v6", fontsize=18)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_iters", type=int, default=10, help="Kernel runs per setting for average time")
    parser.add_argument("--step_idx", type=int, default=1024, help="Fixed step_idx across groups")
    parser.add_argument("--max_ngram_size", type=int, default=3)
    parser.add_argument("--max_draft_tokens", type=int, default=10)
    parser.add_argument("--skip_ncu", action="store_true", help="Skip ncu and set non-time metrics to 0")
    parser.add_argument("--out_png", default=os.path.join(CURRENT_DIR, "profiling_results.png"))
    parser.add_argument("--out_csv", default=os.path.join(CURRENT_DIR, "profiling_results.csv"))
    args = parser.parse_args()

    print("Running full profiling suite...")
    print(f"  num_iters={args.num_iters}, step_idx={args.step_idx}, skip_ncu={args.skip_ncu}")

    results = run_all_experiments(
        num_iters=args.num_iters,
        step_idx=args.step_idx,
        max_ngram_size=args.max_ngram_size,
        max_draft_tokens=args.max_draft_tokens,
        skip_ncu=args.skip_ncu,
    )

    save_csv(results, args.out_csv)
    plot_results(results, args.out_png)

    print(f"Saved raw metrics: {args.out_csv}")
    print(f"Saved figure: {args.out_png}")


if __name__ == "__main__":
    main()