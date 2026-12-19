#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全帽检测离线评测报告生成脚本（仅依赖 Python 标准库，可直接在 RK3588 板端或 PC 上运行）

用法:
    python3 tools/eval_report.py ./eval_out

读取 helmet_eval 生成的 yolo_results.csv / llm_results.csv / run_meta.txt，
输出 eval_out/eval_report.md 并在终端打印核心指标。

评测口径（图片级）:
    - 真违规: 标注中至少有 1 个 head（未戴安全帽）
    - YOLO 报警: YOLO 检出至少 1 个 head
    - 仅 YOLO 报警的图片送大模型复核；YOLO 漏报的图片不在考核范围内（仅作背景信息列出）
"""

import csv
import os
import statistics
import sys
from datetime import datetime


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_meta(path):
    meta = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    meta[k] = v
    return meta


def to_int(x, default=0):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def to_float(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def ratio(a, b):
    return a / b if b else None


def pct(v):
    return "N/A" if v is None else f"{v * 100:.1f}%"


def percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(v, nd=2, unit=""):
    return "N/A" if v is None else f"{v:.{nd}f}{unit}"


def compute_scope(yolo_rows, llm_map):
    """计算某一评测范围（test / valid / 合并）的全部指标"""
    m = {}
    m["n_images"] = len(yolo_rows)
    m["gt_pos"] = sum(1 for r in yolo_rows if to_int(r["gt_head"]) > 0)
    m["gt_neg"] = m["n_images"] - m["gt_pos"]

    alarms = [r for r in yolo_rows if to_int(r["yolo_head"]) > 0]
    m["yolo_alarm"] = len(alarms)
    m["yolo_tp"] = sum(1 for r in alarms if to_int(r["gt_head"]) > 0)
    m["yolo_fp"] = m["yolo_alarm"] - m["yolo_tp"]
    m["yolo_alarm_precision"] = ratio(m["yolo_tp"], m["yolo_alarm"])
    m["yolo_missed"] = sum(1 for r in yolo_rows if to_int(r["gt_head"]) > 0 and to_int(r["yolo_head"]) == 0)

    # 目标级（IoU>=0.5，conf 阈值与线上一致）
    for cls in ("head", "helmet"):
        tp = sum(to_int(r[f"{cls}_tp"]) for r in yolo_rows)
        fp = sum(to_int(r[f"{cls}_fp"]) for r in yolo_rows)
        fn = sum(to_int(r[f"{cls}_fn"]) for r in yolo_rows)
        m[f"obj_{cls}_p"] = ratio(tp, tp + fp)
        m[f"obj_{cls}_r"] = ratio(tp, tp + fn)
        m[f"obj_{cls}_gt"] = tp + fn

    # 大模型复核（仅 YOLO 报警图）
    kept = dropped = filtered = leaked = failed = 0
    llm_exact = yolo_exact = 0
    llm_abs_err, yolo_abs_err = [], []
    killed_samples, leaked_samples = [], []
    for r in alarms:
        key = (r["split"], r["image"])
        lr = llm_map.get(key)
        if lr is None or lr["request_ok"] != "1" or lr["parse_ok"] != "1":
            failed += 1
            continue
        gt_pos = to_int(r["gt_head"]) > 0
        llm_pos = lr["llm_violation"] == "1"
        if gt_pos and llm_pos:
            kept += 1
        elif gt_pos and not llm_pos:
            dropped += 1
            killed_samples.append((r, lr))
        elif not gt_pos and not llm_pos:
            filtered += 1
        else:
            leaked += 1
            leaked_samples.append((r, lr))

        gt_u = to_int(r["gt_head"])
        llm_u = to_int(lr["llm_unhatted"], -1)
        if llm_u >= 0:
            llm_exact += int(llm_u == gt_u)
            llm_abs_err.append(abs(llm_u - gt_u))
        yolo_u = to_int(r["yolo_head"])
        yolo_exact += int(yolo_u == gt_u)
        yolo_abs_err.append(abs(yolo_u - gt_u))

    reviewed = kept + dropped + filtered + leaked
    m.update(
        reviewed=reviewed,
        failed=failed,
        kept=kept,
        dropped=dropped,
        filtered=filtered,
        leaked=leaked,
        tp_reviewed=kept + dropped,
        fp_reviewed=filtered + leaked,
    )
    m["filter_rate"] = ratio(filtered, filtered + leaked)        # 误报过滤率 = 误报降低比例
    m["keep_rate"] = ratio(kept, kept + dropped)                  # 真违规保留率
    m["cascade_precision"] = ratio(kept, kept + leaked)           # 级联报警准确率
    m["yolo_precision_reviewed"] = ratio(kept + dropped, reviewed)  # 同一批已复核图上的 YOLO 准确率
    m["alarm_reduction"] = ratio(reviewed - (kept + leaked), reviewed)  # 报警总量下降比例
    m["llm_count_exact"] = ratio(llm_exact, len(llm_abs_err))
    m["llm_count_mae"] = statistics.mean(llm_abs_err) if llm_abs_err else None
    m["yolo_count_exact"] = ratio(yolo_exact, len(yolo_abs_err))
    m["yolo_count_mae"] = statistics.mean(yolo_abs_err) if yolo_abs_err else None
    m["killed_samples"] = killed_samples
    m["leaked_samples"] = leaked_samples
    return m


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "./eval_out"
    yolo_rows = read_csv(os.path.join(out_dir, "yolo_results.csv"))
    llm_rows = read_csv(os.path.join(out_dir, "llm_results.csv"))
    meta = read_meta(os.path.join(out_dir, "run_meta.txt"))
    if not yolo_rows:
        print(f"[错误] 未找到 {out_dir}/yolo_results.csv，请先运行 helmet_eval")
        sys.exit(1)

    yolo_rows = [r for r in yolo_rows if to_int(r["width"]) > 0]

    # 同一张图若多次复核（断点续跑/重试），优先取成功记录，其次取最后一条
    llm_map = {}
    for r in llm_rows:
        key = (r["split"], r["image"])
        ok = r["request_ok"] == "1" and r["parse_ok"] == "1"
        prev = llm_map.get(key)
        if prev is None or ok or not (prev["request_ok"] == "1" and prev["parse_ok"] == "1"):
            llm_map[key] = r

    splits = []
    for r in yolo_rows:
        if r["split"] not in splits:
            splits.append(r["split"])
    scopes = [(s, [r for r in yolo_rows if r["split"] == s]) for s in splits]
    if len(splits) > 1:
        scopes.append(("合并", yolo_rows))
    results = [(name, compute_scope(rows, llm_map)) for name, rows in scopes]

    # ---------- 性能统计 ----------
    npu_ms = [to_float(r["npu_ms"]) for r in yolo_rows]
    total_ms = [to_float(r["total_ms"]) for r in yolo_rows]
    ok_llm = [r for r in llm_map.values() if r["request_ok"] == "1" and r["parse_ok"] == "1"]
    lat = [to_float(r["latency_sec"]) for r in ok_llm]
    ptok = [to_int(r["prompt_tokens"]) for r in ok_llm if to_int(r["prompt_tokens"], -1) >= 0]
    ctok = [to_int(r["completion_tokens"]) for r in ok_llm if to_int(r["completion_tokens"], -1) >= 0]
    workers = to_int(meta.get("vllm_workers"), 1)
    llm_wall = to_float(meta.get("llm_wall_sec"))
    llm_done = to_int(meta.get("llm_done_this_run"))
    throughput = (llm_done * 60.0 / llm_wall) if llm_wall > 0 and llm_done > 0 else None

    def row(label, key, f=pct):
        return "| " + label + " | " + " | ".join(f(m[key]) for _, m in results) + " |"

    def row_int(label, key):
        return "| " + label + " | " + " | ".join(str(m[key]) for _, m in results) + " |"

    head = "| 指标 | " + " | ".join(name for name, _ in results) + " |"
    sep = "|---|" + "---|" * len(results)

    L = []
    L.append("# 安全帽检测级联评测报告（RK3588 YOLO + KS20 vLLM）\n")
    L.append(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    L.append("## 评测配置\n")
    L.append(f"- YOLO 模型：`{meta.get('model_rknn', '?')}`（RK3588 NPU，conf={meta.get('conf', '?')}，nms={meta.get('nms', '?')}，NPU 核心 {meta.get('npu_core', '?')}）")
    L.append(f"- 复核大模型：`{meta.get('vllm_model', '?')}`（登临 KS20，并发 {workers}，送检图最大边 {meta.get('vllm_max_side', '?')} px）")
    L.append(f"- 数据集划分：{', '.join(splits)}（Hard Hat Workers v5；valid 集在训练时用于挑选最佳轮次，YOLO 指标略偏乐观）")
    L.append("- 口径：图片级，标注含 ≥1 个 head 即为真违规；仅 YOLO 报警图送大模型复核，与线上级联逻辑一致\n")

    L.append("## 一、核心结论：大模型复核效果\n")
    L.append(head)
    L.append(sep)
    L.append(row_int("YOLO 报警图片数", "yolo_alarm"))
    L.append(row_int("　其中 真违规", "yolo_tp"))
    L.append(row_int("　其中 误报", "yolo_fp"))
    L.append(row_int("大模型成功复核数", "reviewed"))
    L.append(row_int("复核失败 / 未完成", "failed"))
    L.append(row("YOLO 报警准确率（复核前）", "yolo_precision_reviewed"))
    L.append(row("**级联报警准确率（复核后）**", "cascade_precision"))
    L.append(row("**误报过滤率（误报降低比例）**", "filter_rate"))
    L.append(row("**真违规保留率**", "keep_rate"))
    L.append(row("报警总量下降比例", "alarm_reduction"))
    L.append("")
    L.append("> 误报过滤率 = 被大模型否决的误报 ÷ YOLO 误报；真违规保留率 = 被大模型确认的真违规 ÷ YOLO 真违规。\n")

    L.append("## 二、复核明细（混淆矩阵）\n")
    L.append(head)
    L.append(sep)
    L.append(row_int("真违规 → 大模型确认（正确保留）", "kept"))
    L.append(row_int("真违规 → 大模型判合规（错杀）", "dropped"))
    L.append(row_int("误报 → 大模型判合规（成功过滤）", "filtered"))
    L.append(row_int("误报 → 大模型确认（漏过）", "leaked"))
    L.append("")

    L.append("## 三、未戴帽人数计数准确性（YOLO 报警图上）\n")
    L.append(head)
    L.append(sep)
    L.append(row("YOLO 计数完全正确比例", "yolo_count_exact"))
    L.append(row("大模型计数完全正确比例", "llm_count_exact"))
    L.append(row("YOLO 计数平均绝对误差（人）", "yolo_count_mae", lambda v: fmt(v, 2)))
    L.append(row("大模型计数平均绝对误差（人）", "llm_count_mae", lambda v: fmt(v, 2)))
    L.append("")

    L.append("## 四、YOLO 目标级精度（RK3588 INT8，IoU≥0.5）\n")
    L.append(head)
    L.append(sep)
    L.append(row("未戴帽 head Precision", "obj_head_p"))
    L.append(row("未戴帽 head Recall", "obj_head_r"))
    L.append(row("戴帽 helmet Precision", "obj_helmet_p"))
    L.append(row("戴帽 helmet Recall", "obj_helmet_r"))
    L.append(row_int("head 标注目标数", "obj_head_gt"))
    L.append(row_int("helmet 标注目标数", "obj_helmet_gt"))
    L.append("")

    L.append("## 五、性能\n")
    L.append("| 指标 | 数值 |")
    L.append("|---|---|")
    L.append(f"| YOLO NPU 推理耗时 平均 / P95 | {fmt(statistics.mean(npu_ms) if npu_ms else None)} / {fmt(percentile(npu_ms, 95))} ms |")
    L.append(f"| YOLO 单张总耗时（含前后处理）平均 / P95 | {fmt(statistics.mean(total_ms) if total_ms else None)} / {fmt(percentile(total_ms, 95))} ms |")
    L.append(f"| YOLO 等效帧率 | {fmt(1000.0 / statistics.mean(total_ms) if total_ms else None, 1)} FPS |")
    L.append(f"| 大模型单次复核时延 平均 | {fmt(statistics.mean(lat) if lat else None)} s |")
    L.append(f"| 大模型单次复核时延 P50 / P95 / 最大 | {fmt(percentile(lat, 50))} / {fmt(percentile(lat, 95))} / {fmt(max(lat) if lat else None)} s |")
    L.append(f"| 平均输入 / 输出 tokens | {fmt(statistics.mean(ptok) if ptok else None, 0)} / {fmt(statistics.mean(ctok) if ctok else None, 1)} |")
    L.append(f"| 大模型复核吞吐（并发 {workers}） | {fmt(throughput, 1)} 张/分钟 |")
    L.append("")
    if workers > 1:
        L.append(f"> 时延在 {workers} 路并发下测得，会高于单请求时延；如需单请求时延可用 `--workers 1` 重跑。\n")

    L.append("## 六、背景信息（不计入考核）\n")
    for name, m in results:
        L.append(f"- {name}：共 {m['n_images']} 张，真违规 {m['gt_pos']} 张，全员戴帽 {m['gt_neg']} 张；YOLO 漏报 {m['yolo_missed']} 张（级联架构无法补救，本次不考核）")
    L.append("")

    all_m = results[-1][1]
    L.append("## 七、典型错例（便于人工复查）\n")
    L.append(f"### 真违规被大模型错杀（共 {len(all_m['killed_samples'])} 张，最多列 30 张）\n")
    L.append("| 划分 | 图片 | 真值未戴 | YOLO未戴 | 大模型输出 |")
    L.append("|---|---|---|---|---|")
    for r, lr in all_m["killed_samples"][:30]:
        raw = (lr.get("raw_output") or "").replace("|", "/").replace("`", "")
        L.append(f"| {r['split']} | {r['image']} | {r['gt_head']} | {r['yolo_head']} | {raw} |")
    L.append("")
    L.append(f"### 误报未被大模型过滤（共 {len(all_m['leaked_samples'])} 张，最多列 30 张）\n")
    L.append("| 划分 | 图片 | 真值未戴 | YOLO未戴 | 大模型输出 |")
    L.append("|---|---|---|---|---|")
    for r, lr in all_m["leaked_samples"][:30]:
        raw = (lr.get("raw_output") or "").replace("|", "/").replace("`", "")
        L.append(f"| {r['split']} | {r['image']} | {r['gt_head']} | {r['yolo_head']} | {raw} |")
    L.append("")

    report_path = os.path.join(out_dir, "eval_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    # ---------- 终端摘要 ----------
    print("=" * 60)
    for name, m in results:
        print(f"[{name}] YOLO报警 {m['yolo_alarm']} 张（真违规 {m['yolo_tp']} / 误报 {m['yolo_fp']}），已复核 {m['reviewed']}，失败 {m['failed']}")
        print(f"    报警准确率 {pct(m['yolo_precision_reviewed'])} -> {pct(m['cascade_precision'])}"
              f" | 误报过滤率 {pct(m['filter_rate'])} | 真违规保留率 {pct(m['keep_rate'])}")
    print(f"YOLO NPU 平均 {fmt(statistics.mean(npu_ms) if npu_ms else None)} ms | "
          f"大模型时延 平均 {fmt(statistics.mean(lat) if lat else None)} s, P95 {fmt(percentile(lat, 95))} s | "
          f"吞吐 {fmt(throughput, 1)} 张/分钟")
    print("=" * 60)
    print(f"完整报告已保存: {report_path}")


if __name__ == "__main__":
    main()
