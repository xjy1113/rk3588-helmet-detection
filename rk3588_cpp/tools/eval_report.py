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
    - 仅 YOLO 报警的图片送大模型复核；未报警图片保留原判，所有有效图片参加两组评测
"""

import csv
import os
import statistics
import sys
from datetime import datetime


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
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
    return "N/A" if v is None else f"{v * 100:.2f}%"


def percentile(values, p):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def fmt(v, nd=2, unit=""):
    return "N/A" if v is None else f"{v:.{nd}f}{unit}"


def valid_review(r):
    return bool(r and r["request_ok"] == "1" and r["parse_ok"] == "1"
                and r.get("llm_violation") in ("0", "1"))


def image_metrics(tp, fp, fn, tn):
    """每张图只计一次。正类为至少一人未戴帽。"""
    n = tp + fp + fn + tn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, alarms=tp + fp,
                fpr=ratio(fp, fp + tn), fnr=ratio(fn, tp + fn),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                accuracy=ratio(tp + tn, n), error=ratio(fp + fn, n))


def relative_drop(before, after):
    if before is None or after is None:
        return None
    return ratio(before - after, before)


def image_comparison(m):
    """从复核前后的四格计数构造完整混淆矩阵。复核缺失时不推测最终结论。"""
    tp, fp = m["yolo_tp"], m["yolo_fp"]
    fn, tn = m["gt_pos"] - tp, m["gt_neg"] - fp
    before = image_metrics(tp, fp, fn, tn)
    if m["failed"]:
        after = dict.fromkeys(before)
    else:
        # YOLO 未报警的图保持原判。复核否决分别把 TP 移到 FN、FP 移到 TN。
        after = image_metrics(m["kept"], m["leaked"],
                              fn + m["dropped"], tn + m["filtered"])
    m["yolo"], m["cascade"] = before, after
    m["fpr_drop"] = relative_drop(before["fpr"], after["fpr"])
    m["alarm_reduction"] = relative_drop(before["alarms"], after["alarms"])


def comparison_table(name, m):
    a, b = m["yolo"], m["cascade"]
    lines = [
        f"## {name}\n",
        f"共 {m['n_images']:,} 张，标注违规 {m['gt_pos']:,} 张，合规 {m['gt_neg']:,} 张。"
        f"复核完成 {m['reviewed']}/{m['yolo_alarm']} 张。\n",
    ]
    if m["failed"]:
        lines.append(f"> {m['failed']} 张报警图缺少有效复核结果，暂不计算本组协同指标和降幅。\n")
    else:
        drop = pct(m["fpr_drop"])
        lines.append(f"**误报率相对降幅为 {drop}**。复核过滤了 {m['filtered']} 张误报，"
                     f"新增 {m['dropped']} 张漏报。\n")
    lines.extend(["| 图片级指标 | 仅 YOLO | YOLO + 大模型 | 变化（协同 − YOLO） |",
                  "|:---|---:|---:|---:|"])
    for key, label in [
        ("alarms", "报警数"), ("tp", "正确报警 TP"), ("fp", "误报 FP"),
        ("fn", "漏报 FN"), ("tn", "正确放行 TN"),
        ("fpr", "**误报率 FPR**"), ("fnr", "漏报率 FNR"),
        ("precision", "精确率 Precision"), ("recall", "召回率 Recall"),
        ("accuracy", "准确率 Accuracy"), ("error", "**总体误判率**"),
    ]:
        x, y = a[key], b[key]
        change = "—"
        if key in ("alarms", "tp", "fp", "fn", "tn"):
            if y is not None:
                change = f"{y - x:+d} 张"
            left, right = str(x), str(y) if y is not None else "N/A"
        else:
            if x is not None and y is not None:
                change = f"{(y - x) * 100:+.2f} 个百分点"
            left, right = pct(x), pct(y)
        lines.append(f"| {label} | {left} | {right} | {change} |")
    lines.append("")
    return lines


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
        if not valid_review(lr):
            failed += 1
            continue
        if any(lr.get(field) != r[field] for field in ("gt_head", "yolo_head")):
            raise ValueError(f"{key} 的标签或 YOLO 计数与复核记录不一致，请核对两份 CSV")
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
        count_pairs=len(llm_abs_err),
        missing_dropped=sum(to_int(lr["llm_unhatted"], -1) < 0 for _, lr in killed_samples),
    )
    image_comparison(m)
    m["filter_rate"] = ratio(filtered, filtered + leaked)
    m["keep_rate"] = ratio(kept, kept + dropped)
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

    n_raw = len(yolo_rows)
    yolo_rows = [r for r in yolo_rows if to_int(r["width"]) > 0 and to_int(r["height"]) > 0]
    if not yolo_rows:
        sys.exit("没有可评测的图片")
    seen, alarm_keys = set(), set()
    for r in yolo_rows:
        key = (r["split"], r["image"])
        if key in seen:
            sys.exit(f"YOLO 记录重复，无法按图评测：{key}")
        seen.add(key)
        if any(not (r.get(k) or "").isdigit() for k in ("gt_head", "yolo_head")):
            sys.exit(f"无效的标注或预测人数：{key}")
        if int(r["yolo_head"]) > 0:
            alarm_keys.add(key)

    # 同一张图若多次复核（断点续跑/重试），优先取成功记录，其次取最后一条
    llm_map = {}
    for r in llm_rows:
        key = (r["split"], r["image"])
        if key not in alarm_keys:
            continue
        if valid_review(r) or not valid_review(llm_map.get(key)):
            llm_map[key] = r

    splits = sorted({r["split"] for r in yolo_rows},
                    key=lambda s: ({"test": 0, "valid": 1}.get(s, 2), s))
    scopes = [(s, [r for r in yolo_rows if r["split"] == s]) for s in splits]
    if len(splits) > 1:
        scopes.append(("合并（" + " + ".join(splits) + "）", yolo_rows))
    results = [(name, compute_scope(rows, llm_map)) for name, rows in scopes]

    # ---------- 性能统计 ----------
    npu_ms = [to_float(r["npu_ms"]) for r in yolo_rows]
    total_ms = [to_float(r["total_ms"]) for r in yolo_rows]
    ok_llm = [r for r in llm_map.values() if valid_review(r)]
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
    L.append("# 安全帽检测评测报告 · YOLO 与大小模型协同对比\n")
    L.append(f"生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}。"
             "本报告使用已有的 `yolo_results.csv` 和 `llm_results.csv`，未重新推理。\n")
    L.append("## 图片级评测方法\n")
    L.append("- 两组逐图对照同一份标注。标注中至少有一个 `head` 即为违规，YOLO 检出至少一个 `head` 即报警。")
    L.append("- 协同组仅对报警图片使用 CSV 中的 `llm_violation`。未报警图片保留 YOLO 结论，初筛漏报计入两组。")
    L.append("- 离线评测将整图按最长边限制缩放后送检。实时视频按轨迹去重并按需裁剪，图片级误报率降幅不能直接用于估算视频事件级降幅。")
    L.append("- 误报率 = FP / 合规图片数，漏报率 = FN / 违规图片数，总体误判率 = (FP + FN) / 全部有效图片数。")
    L.append("- 误报率相对降幅 = (初筛误报率 − 协同误报率) / 初筛误报率。表中变化按未舍入值计算，分母为零时显示 N/A。")
    if len(splits) > 1:
        L.append("- 合并结果按各组图片数和混淆矩阵汇总重算。")
    if "valid" in splits:
        L.append("- valid 曾用于选择最佳训练轮次，建议以 test 评估泛化效果。")
    if n_raw != len(yolo_rows):
        L.append(f"- 两组共同排除 {n_raw - len(yolo_rows)} 张宽高无效的图片。")
    L.append("")
    for name, m in results:
        L.extend(comparison_table(name, m))

    all_m = results[-1][1]
    L.append("## 大模型复核明细\n")
    L.append("下表仅统计 YOLO 报警图。过滤率和保留率的分母分别为完成复核的误报数和真违规数。\n")
    L.append(head)
    L.append(sep)
    L.append(row_int("YOLO 报警图片数", "yolo_alarm"))
    L.append(row_int("有效复核", "reviewed"))
    L.append(row_int("复核失败或未完成", "failed"))
    L.append(row_int("保留的真违规", "kept"))
    L.append(row_int("被否决的真违规（新增漏报）", "dropped"))
    L.append(row_int("其中缺少有效未戴帽人数", "missing_dropped"))
    L.append(row_int("成功过滤的误报", "filtered"))
    L.append(row_int("复核后仍保留的误报", "leaked"))
    L.append(row("误报过滤率", "filter_rate"))
    L.append(row("真违规保留率", "keep_rate"))
    L.append(row("报警总量相对降幅", "alarm_reduction"))
    L.append("")
    if all_m["missing_dropped"]:
        L.append(f"> 新增漏报中有 {all_m['missing_dropped']} 张缺少有效的 `llm_unhatted` 计数。"
                 "本报告沿用日志中的报警结论，未用当前解析器重新判定。\n")

    L.append("## 未戴帽人数统计\n")
    L.append("两种模型在同一批复核成功且未戴帽人数有效的图片上比较。计数缺失只影响本节样本范围。\n")
    L.append(head)
    L.append(sep)
    L.append(row_int("可比较图片数", "count_pairs"))
    L.append(row("YOLO 计数完全正确比例", "yolo_count_exact"))
    L.append(row("大模型计数完全正确比例", "llm_count_exact"))
    L.append(row("YOLO 平均绝对误差（人）", "yolo_count_mae", fmt))
    L.append(row("大模型平均绝对误差（人）", "llm_count_mae", fmt))
    L.append("")

    L.append("## YOLO 目标级精度（RK3588 INT8，IoU ≥ 0.5）\n")
    L.append(head)
    L.append(sep)
    L.append(row("未戴帽 head Precision", "obj_head_p"))
    L.append(row("未戴帽 head Recall", "obj_head_r"))
    L.append(row("戴帽 helmet Precision", "obj_helmet_p"))
    L.append(row("戴帽 helmet Recall", "obj_helmet_r"))
    L.append(row_int("head 标注目标数", "obj_head_gt"))
    L.append(row_int("helmet 标注目标数", "obj_helmet_gt"))
    L.append("")

    L.append("## 运行配置与性能\n")
    L.append(f"- YOLO 模型：`{meta.get('model_rknn', '?')}`（RK3588 NPU，conf={meta.get('conf', '?')}，nms={meta.get('nms', '?')}，NPU 核心 {meta.get('npu_core', '?')}）")
    L.append(f"- 复核大模型：`{meta.get('vllm_model', '?')}`（登临 KS20，并发 {workers}，送检图最大边 {meta.get('vllm_max_side', '?')} px）")
    L.append("")
    L.append("| 指标 | 数值 |")
    L.append("|---|---|")
    L.append(f"| YOLO NPU 推理耗时 平均 / P95 | {fmt(statistics.mean(npu_ms) if npu_ms else None)} / {fmt(percentile(npu_ms, 95))} ms |")
    L.append(f"| YOLO 单张总耗时（含前后处理）平均 / P95 | {fmt(statistics.mean(total_ms) if total_ms else None)} / {fmt(percentile(total_ms, 95))} ms |")
    L.append(f"| YOLO 等效帧率 | {fmt(ratio(1000.0, statistics.mean(total_ms)), 1)} FPS |")
    L.append(f"| 大模型单次复核时延 平均 | {fmt(statistics.mean(lat) if lat else None)} s |")
    L.append(f"| 大模型单次复核时延 P50 / P95 / 最大 | {fmt(percentile(lat, 50))} / {fmt(percentile(lat, 95))} / {fmt(max(lat) if lat else None)} s |")
    L.append(f"| 平均输入 / 输出 tokens | {fmt(statistics.mean(ptok) if ptok else None, 0)} / {fmt(statistics.mean(ctok) if ctok else None, 1)} |")
    L.append(f"| 大模型复核吞吐（并发 {workers}） | {fmt(throughput, 1)} 张/分钟 |")
    L.append("")
    L.append("## 复核错例\n")
    for title, samples in [("新增漏报", all_m["killed_samples"]),
                           ("保留的误报", all_m["leaked_samples"])]:
        L.append(f"### {title}（共 {len(samples)} 张，最多展示 30 张）\n")
        L.append("| 划分 | 图片 | 标注未戴 | YOLO 未戴 | 大模型未戴 | 大模型输出 |")
        L.append("|---|---|---:|---:|---:|---|")
        for r, lr in samples[:30]:
            raw = " ".join((lr.get("raw_output") or "").split()).replace("|", "/").replace("`", "")
            count = lr["llm_unhatted"] if to_int(lr["llm_unhatted"], -1) >= 0 else "缺失"
            L.append(f"| {r['split']} | {r['image']} | {r['gt_head']} | {r['yolo_head']} | {count} | `{raw}` |")
        L.append("")

    report_path = os.path.join(out_dir, "eval_report.md")
    with open(report_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))

    # ---------- 终端摘要 ----------
    print("=" * 60)
    for name, m in results:
        a, b = m["yolo"], m["cascade"]
        print(f"[{name}] {m['n_images']} 张，复核 {m['reviewed']}/{m['yolo_alarm']} 张")
        print(f"    误报率 {pct(a['fpr'])} -> {pct(b['fpr'])}，相对降幅 {pct(m['fpr_drop'])}"
              f" | 召回率 {pct(a['recall'])} -> {pct(b['recall'])}"
              f" | 总体误判率 {pct(a['error'])} -> {pct(b['error'])}")
    print(f"YOLO NPU 平均 {fmt(statistics.mean(npu_ms) if npu_ms else None)} ms | "
          f"大模型时延 平均 {fmt(statistics.mean(lat) if lat else None)} s, P95 {fmt(percentile(lat, 95))} s | "
          f"吞吐 {fmt(throughput, 1)} 张/分钟")
    print("=" * 60)
    print(f"完整报告已保存: {report_path}")


if __name__ == "__main__":
    main()
