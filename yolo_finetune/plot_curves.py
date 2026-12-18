#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 Ultralytics 训练日志 results.csv 绘制高清训练收敛曲线图 (300 DPI PNG)
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = PROJECT_DIR / "runs" / "detect" / "helmet_yolov8n_50ep" / "results.csv"


def load_results(csv_path: Path) -> dict:
    cols = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                key = k.strip()
                cols.setdefault(key, []).append(float(v.strip()))
    return cols


def main():
    parser = argparse.ArgumentParser(description="绘制 YOLO 训练收敛曲线")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_CSV), help="results.csv 文件路径")
    parser.add_argument("--out", type=str, default="", help="输出图片路径（默认保存在同目录 convergence_summary.png）")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"未找到训练日志: {csv_path}")

    d = load_results(csv_path)
    ep = d["epoch"]
    best_idx = max(range(len(ep)), key=lambda i: 0.1 * d["metrics/mAP50(B)"][i] + 0.9 * d["metrics/mAP50-95(B)"][i])
    best_ep = int(ep[best_idx])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)

    # 1. Precision / Recall / mAP
    ax = axes[0]
    ax.plot(ep, d["metrics/mAP50(B)"], label="mAP@0.5", linewidth=2.2, color="#10b981")
    ax.plot(ep, d["metrics/precision(B)"], label="Precision", linewidth=1.6, color="#f59e0b")
    ax.plot(ep, d["metrics/recall(B)"], label="Recall", linewidth=1.6, color="#a855f7")
    ax.plot(ep, d["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", linewidth=2.2, color="#0ea5e9")
    ax.axvline(best_ep, linestyle="--", color="#0ea5e9", alpha=0.6, label=f"Best (Ep {best_ep})")
    ax.set_title("Validation Accuracy Metrics")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5)

    # 2. Train vs Val Loss
    ax = axes[1]
    ax.plot(ep, d["train/box_loss"], label="Train Box", color="#0ea5e9", linewidth=1.8)
    ax.plot(ep, d["val/box_loss"], label="Val Box", color="#0ea5e9", linestyle="--", linewidth=1.6)
    ax.plot(ep, d["train/dfl_loss"], label="Train DFL", color="#f59e0b", linewidth=1.8)
    ax.plot(ep, d["val/dfl_loss"], label="Val DFL", color="#f59e0b", linestyle="--", linewidth=1.6)
    ax.plot(ep, d["train/cls_loss"], label="Train Cls", color="#10b981", linewidth=1.8)
    ax.plot(ep, d["val/cls_loss"], label="Val Cls", color="#10b981", linestyle="--", linewidth=1.6)
    ax.axvline(41, linestyle=":", color="#f97316", alpha=0.8, label="Close Mosaic (Ep 41)")
    ax.set_title("Train vs Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)

    # 3. Learning Rate
    ax = axes[2]
    ax.plot(ep, d["lr/pg0"], label="Cosine LR", color="#ec4899", linewidth=2.2)
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    out_path = Path(args.out) if args.out else (csv_path.parent / "convergence_summary.png")
    fig.savefig(out_path, dpi=300)
    print(f"[完成] 高清收敛曲线图已保存至: {out_path}")


if __name__ == "__main__":
    main()
