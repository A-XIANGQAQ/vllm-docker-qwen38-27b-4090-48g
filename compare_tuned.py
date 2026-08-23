#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compare_tuned.py — 三方 w8a8 block fp8 tuned 配置实测对比与择优合并

对比三个来源的 vLLM w8a8 block fp8 Triton 内核调优配置:
  online  线上 vllm 源码树 configs 目录(实际生效)
  local   本地 benchmark 产物(vllm_benchmark_block_fp8/tuned_configs)
  remote  远程 GitHub 仓库 tuned_configs(/tmp/remote_tuned)

对每个 (N, K) 形状 × 18 个 M 档,分别用各源配置实测 kernel 耗时,
逐档取最优(差异 <2% 视为平手,优先 online 最小变更),
生成 merged 配置 + CSV 报告。

用法:
  python compare_tuned.py --outdir compare_out_20260823
  python compare_tuned.py --quick                       # 仅 M∈{32..1024} 粗筛
  python compare_tuned.py --all-shapes                  # 单源独有形状也实测

注意:需在 vllm 环境下运行,且 GPU 空闲(会执行真实 matmul)。
计时方法与 benchmark_w8a8_block_fp8.py 一致(5 warmup + 10 iters CUDA event)。
"""

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime

import torch

from benchmark_w8a8_block_fp8 import w8a8_block_matmul, benchmark_config

# ---------------------------------------------------------------- 常量

DEFAULT_M_TIERS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512,
                   1024, 1536, 2048, 3072, 4096]
QUICK_M_TIERS = [32, 64, 128, 256, 512, 1024]
DEVICE_NAME = "NVIDIA_GeForce_RTX_4090"
BLOCK_N, BLOCK_K = 128, 128
NUM_ITERS = 10
TIE_RATIO = 1.02  # 差异 <2% 视为平手

# Qwen3.8-27B-FP8 实际 2D 权重形状 (N=out_features, K=in_features),
# 从 safetensors 头部读取;也可用 --model-shapes 覆盖
MODEL_SHAPES_NK = [
    (17408, 5120), (5120, 17408), (10240, 5120), (6144, 5120),
    (5120, 6144), (12288, 5120), (1024, 5120), (48, 5120),
]

CONFIG_RE = re.compile(
    r"N=(\d+),K=(\d+),device_name=([^,]+),dtype=fp8_w8a8,"
    r"block_shape=\[(\d+),(\d+)\]\.json"
)

# 来源显示顺序即平手优先级:online > local > remote
SOURCE_ORDER = ["online", "local", "remote"]


# ---------------------------------------------------------------- 配置加载

def load_config_dir(dirpath: str) -> dict:
    """扫描目录,按文件名正则解析 w8a8 block fp8 tuned 配置。

    返回 {(N, K): {M_str: config}};仅收 device_name 匹配、
    block_shape=[128,128] 的 JSON。
    """
    result = {}
    if not os.path.isdir(dirpath):
        print(f"[load_config_dir] 目录不存在,跳过: {dirpath}")
        return result
    for fname in sorted(os.listdir(dirpath)):
        m = CONFIG_RE.match(fname)
        if not m:
            continue
        n, k = int(m.group(1)), int(m.group(2))
        device = m.group(3)
        block_shape = (int(m.group(4)), int(m.group(5)))
        if device != DEVICE_NAME or block_shape != (BLOCK_N, BLOCK_K):
            continue
        fpath = os.path.join(dirpath, fname)
        try:
            with open(fpath) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[load_config_dir] 读取失败 {fname}: {e}")
            continue
        result[(n, k)] = {str(kk): vv for kk, vv in data.items()}
    return result


def effective_config(configs_by_m: dict, m: int) -> dict:
    """按 vLLM 运行时规则取配置:min(configs.keys(), key=|int(k)-M|)。

    单档文件(如远程小文件仅 M=32)对所有 M 档都返回该档配置,
    与 fp8_utils.py::get_w8a8_block_fp8_configs 的取档逻辑一致。
    """
    key = min(configs_by_m.keys(), key=lambda k: abs(int(k) - m))
    return configs_by_m[key]


# ---------------------------------------------------------------- 计时

def make_io(M: int, N: int, K: int, seed: int = 0) -> tuple:
    """生成随机 fp8 输入,与 benchmark_w8a8_block_fp8.py::tune() 同源。"""
    torch.manual_seed(seed)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A = ((torch.rand(M, K, dtype=torch.float32, device="cuda") - 0.5)
         * 2 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)
    B = ((torch.rand(N, K, dtype=torch.float32, device="cuda") - 0.5)
         * 2 * fp8_max).clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

    k_tiles = (K + BLOCK_K - 1) // BLOCK_K
    n_tiles = (N + BLOCK_N - 1) // BLOCK_N
    As = torch.rand(M, k_tiles, dtype=torch.float32, device="cuda") * 1e-2
    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32, device="cuda") * 1e-2
    return A, B, As, Bs


def measure(M: int, N: int, K: int, config: dict, seed: int) -> tuple:
    """实测单个 (M, shape, config) 的 kernel 平均耗时(微秒)。

    返回 (time_us, status);编译失败返回 (inf, "compile_error") 不中断。
    """
    A, B, As, Bs = make_io(M, N, K, seed)
    block_size = [BLOCK_N, BLOCK_K]
    try:
        time_us = benchmark_config(A, B, As, Bs, block_size, config,
                                   num_iters=NUM_ITERS)
        return time_us, "ok"
    except Exception as e:
        print(f"  [compile_error] M={M} N={N} K={K} "
              f"{config.get('BLOCK_SIZE_M')}x{config.get('BLOCK_SIZE_N')}: {e}")
        return float("inf"), "compile_error"


def benchmark_shape(shape: tuple, sources: dict, m_tiers: list,
                    seed: int, memo: dict) -> list:
    """对 shape 下每个 source × M 档实测;memo 按 (N,K,M,config) 去重。"""
    n, k = shape
    rows = []
    for source in SOURCE_ORDER:
        configs_by_m = sources.get(source, {}).get((n, k))
        if not configs_by_m:
            continue
        for m in m_tiers:
            config = effective_config(configs_by_m, m)
            memo_key = (n, k, m, json.dumps(config, sort_keys=True))
            if memo_key in memo:
                time_us, status = memo[memo_key]
            else:
                time_us, status = measure(m, n, k, config, seed)
                memo[memo_key] = (time_us, status)
            rows.append({
                "shape_N": n, "shape_K": k, "M": m, "source": source,
                "time_us": time_us, "status": status,
                **config,
            })
    return rows


# ---------------------------------------------------------------- 择优

def pick_winner(rows: list) -> dict:
    """逐 (shape, M) 择优:min time;与最优差 <2% 视为平手,按 SOURCE_ORDER
    优先级取(source 越靠前越优先,最小变更)。"""
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return None
    best = min(r["time_us"] for r in ok)
    ties = [r for r in ok if r["time_us"] <= best * TIE_RATIO]
    winner = min(ties, key=lambda r: SOURCE_ORDER.index(r["source"]))
    winner = dict(winner)
    winner["winner_time_us"] = winner["time_us"]
    winner["tie_flag"] = len(ties) > 1
    return winner


# ---------------------------------------------------------------- 输出

def build_merged(winners: list, outdir: str) -> None:
    """按 vLLM 命名规则写出逐档择优的 merged JSON + merge_report.json。"""
    merged_dir = os.path.join(outdir, "merged_configs")
    os.makedirs(merged_dir, exist_ok=True)

    by_shape = {}
    for w in winners:
        by_shape.setdefault((w["shape_N"], w["shape_K"]), {})[str(w["M"])] = w

    merge_report = {}
    for (n, k), m_map in sorted(by_shape.items()):
        fname = (f"N={n},K={k},device_name={DEVICE_NAME},"
                 f"dtype=fp8_w8a8,block_shape=[{BLOCK_N},{BLOCK_K}].json")
        merged = {
            m: {kk: m_map[m][kk] for kk in
                ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K",
                 "GROUP_SIZE_M", "num_warps", "num_stages")}
            for m in sorted(m_map, key=int)
        }
        with open(os.path.join(merged_dir, fname), "w") as f:
            json.dump(merged, f, indent=4)
        merge_report[fname] = {
            "shape": [n, k],
            "sources": {
                m: {
                    "winner": m_map[m]["source"],
                    "time_us": m_map[m]["winner_time_us"],
                    "tie": m_map[m]["tie_flag"],
                } for m in sorted(m_map, key=int)
            },
        }
    with open(os.path.join(outdir, "merge_report.json"), "w") as f:
        json.dump(merge_report, f, indent=2, ensure_ascii=False)
    print(f"[merged] {len(by_shape)} 个形状 -> {merged_dir}")


def write_report(rows: list, winners: list, outdir: str, stamp: str) -> None:
    """写 measurements CSV 与 winners CSV。"""
    with open(os.path.join(outdir, f"compare_report_{stamp}.csv"),
              "w", newline="") as f:
        fieldnames = ["shape_N", "shape_K", "M", "source", "BLOCK_SIZE_M",
                      "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M",
                      "num_warps", "num_stages", "time_us", "status"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(outdir, f"winners_{stamp}.csv"),
              "w", newline="") as f:
        fieldnames = ["shape_N", "shape_K", "M", "winner_source",
                      "winner_time_us", "online_time_us", "speedup_vs_online",
                      "tie_flag"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        online_times = {
            (r["shape_N"], r["shape_K"], r["M"]): r["time_us"]
            for r in rows if r["source"] == "online" and r["status"] == "ok"
        }
        for w in sorted(winners, key=lambda r: (r["shape_N"], r["shape_K"],
                                                r["M"])):
            o = online_times.get((w["shape_N"], w["shape_K"], w["M"]))
            writer.writerow({
                "shape_N": w["shape_N"], "shape_K": w["shape_K"],
                "M": w["M"], "winner_source": w["source"],
                "winner_time_us": f"{w['winner_time_us']:.1f}",
                "online_time_us": f"{o:.1f}" if o else "",
                "speedup_vs_online":
                    f"{o / w['winner_time_us']:.4f}" if o else "",
                "tie_flag": w["tie_flag"],
            })


def summarize(rows: list, winners: list) -> None:
    """终端汇总:每个实测形状的源覆盖、winner 分布、对线上加速比。"""
    shapes = sorted({(r["shape_N"], r["shape_K"]) for r in rows})
    print("\n================ 实测汇总 ================")
    for (n, k) in shapes:
        shape_rows = [r for r in rows if r["shape_N"] == n and r["shape_K"] == k]
        cov = {s: f"{sum(1 for r in shape_rows if r['source'] == s)}档"
               for s in SOURCE_ORDER
               if any(r["source"] == s for r in shape_rows)}
        ws = [w for w in winners if w["shape_N"] == n and w["shape_K"] == k]
        dist = {}
        for w in ws:
            dist[w["source"]] = dist.get(w["source"], 0) + 1
        # 对线上几何平均加速比
        import math
        online_times = {
            r["M"]: r["time_us"]
            for r in shape_rows if r["source"] == "online"
            and r["status"] == "ok"
        }
        ratios = []
        for w in ws:
            o = online_times.get(w["M"])
            if o:
                ratios.append(o / w["winner_time_us"])
        geo = (math.exp(sum(math.log(r) for r in ratios) / len(ratios))
               if ratios else float("nan"))
        print(f"N={n:<6} K={k:<6} 覆盖: {cov} | "
              f"winner: {dist} | 对线上几何加速比: {geo:.4f}x")

    # Gated DeltaNet chunk kernel 实际 M≈chunk_size 的专项档位
    print("\n---- M∈{32,64,128} 专项(DeltaNet chunk 实际档位) ----")
    for (n, k) in shapes:
        ws = [w for w in winners if w["shape_N"] == n and w["shape_K"] == k
              and w["M"] in (32, 64, 128)]
        line = f"N={n:<6} K={k:<6} " + " | ".join(
            f"M={w['M']}: {w['source']}({w['winner_time_us']:.1f}us)"
            for w in sorted(ws, key=lambda r: r["M"])
        )
        print(line)
    print("==========================================")


# ---------------------------------------------------------------- 入口

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online-dir", default=(
        "/home/gfyd-ai/vllm/vllm/model_executor/layers/"
        "quantization/utils/configs"), help="线上生效的 configs 目录")
    parser.add_argument("--remote-dir", default="/tmp/remote_tuned",
                        help="远程仓库 tuned_configs 目录")
    parser.add_argument("--local-dir", default=(
        "/home/gfyd-ai/vllm_benchmark_block_fp8/tuned_configs"),
        help="本地 benchmark 产物目录")
    parser.add_argument("--outdir", default=(
        "/home/gfyd-ai/vllm_benchmark_block_fp8/compare_out"),
        help="输出目录(报告 CSV + merged_configs)")
    parser.add_argument("--model-shapes", default=None,
                        help="模型权重形状,分号分隔 'N,K;N,K'(默认内置 Qwen3.8-27B 形状)")
    parser.add_argument("--m-tiers", default=None,
                        help="逗号分隔的 M 档位列表(默认 18 档)")
    parser.add_argument("--quick", action="store_true",
                        help="仅测 M∈{32,64,128,256,512,1024} 粗筛")
    parser.add_argument("--all-shapes", action="store_true",
                        help="单源独有形状也实测(默认只测模型相关/多方共有)")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    return parser.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        sys.exit("错误: 无可用 CUDA 设备(需 GPU 空闲时运行)")

    if args.model_shapes:
        model_shapes = [tuple(map(int, p.split(",")))
                        for p in args.model_shapes.split(";") if p]
    else:
        model_shapes = list(MODEL_SHAPES_NK)

    m_tiers = args.m_tiers and [int(x) for x in args.m_tiers.split(",")] \
        or (QUICK_M_TIERS if args.quick else DEFAULT_M_TIERS)

    # ---- 加载三方配置 ----
    raw = {
        "online": load_config_dir(args.online_dir),
        "local": load_config_dir(args.local_dir),
        "remote": load_config_dir(args.remote_dir),
    }
    for s in SOURCE_ORDER:
        print(f"[sources] {s}: {len(raw[s])} 个形状")

    # ---- 候选形状 ----
    all_file_shapes = set()
    for s in SOURCE_ORDER:
        all_file_shapes |= set(raw[s].keys())
    model_set = set(model_shapes)

    # 覆盖度:形状被几个源拥有
    coverage = {shp: sum(1 for s in SOURCE_ORDER if shp in raw[s])
                for shp in all_file_shapes}

    if args.all_shapes:
        candidates = sorted(model_set | all_file_shapes)
    else:
        # 模型形状(有任一配置) ∪ 至少两方覆盖的形状
        candidates = sorted(
            {shp for shp in model_set if coverage.get(shp, 0) >= 1}
            | {shp for shp in all_file_shapes if coverage[shp] >= 2}
        )

    print(f"[shapes] 模型形状 {len(model_set)} 个, 文件形状 "
          f"{len(all_file_shapes)} 个, 实测 {len(candidates)} 个")
    for shp in sorted(model_set):
        if coverage.get(shp, 0) == 0:
            print(f"  [no_config] 模型形状 {shp} 无任何 tuned 配置(走默认 kernel)")

    # ---- 实测 ----
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.outdir, exist_ok=True)
    memo = {}
    all_rows = []
    for (n, k) in candidates:
        rows = benchmark_shape((n, k), raw, m_tiers, args.seed, memo)
        all_rows.extend(rows)
        n_ok = sum(1 for r in rows if r["status"] == "ok")
        print(f"[bench] N={n} K={k}: {n_ok}/{len(rows)} 点 ok")
    assert all_rows, "没有任何可测点,检查配置目录路径"

    # ---- 择优与输出 ----
    winners = []
    for m in m_tiers:
        for (n, k) in candidates:
            group = [r for r in all_rows
                     if r["shape_N"] == n and r["shape_K"] == k
                     and r["M"] == m]
            if not group:
                continue
            w = pick_winner(group)
            if w:
                winners.append(w)

    write_report(all_rows, winners, args.outdir, stamp)
    build_merged(winners, args.outdir)
    summarize(all_rows, winners)
    n_err = sum(1 for r in all_rows if r["status"] == "compile_error")
    print(f"[done] 完成, compile_error 点数: {n_err}; "
          f"输出: {args.outdir}/")


if __name__ == "__main__":
    main()
