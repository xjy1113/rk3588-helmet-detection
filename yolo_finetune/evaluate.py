#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全帽检测模型独立测试集 (test / val) 精度评估脚本
输出整体与分类别 (0: head 未戴帽, 1: helmet 已戴帽) 的 Precision、Recall、mAP50、mAP50-95。
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / "runs" / "detect" / "helmet_yolov8n" / "weights" / "best.pt"
DEFAULT_YAML = PROJECT_DIR / "configs" / "helmet_data.yaml"


def main():
    parser = argparse.ArgumentParser(description="评估微调后的安全帽检测模型")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="训练得到的 best.pt 路径")
    parser.add_argument("--data", type=str, default=str(DEFAULT_YAML), help="数据集 YAML 配置路径")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="评估使用的数据集划分")
    parser.add_argument("--imgsz", type=int, default=640, help="评估图像尺寸")
    parser.add_argument("--batch", type=int, default=16, help="评估 Batch Size")
    parser.add_argument("--device", type=str, default="0", help="推理设备，如 '0' 或 'cpu'")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.exists():
        raise FileNotFoundError(f"未找到模型权重: {weights_path}")

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(PROJECT_DIR / "runs" / "val"),
        name=f"eval_{args.split}",
        plots=True,
    )

    print("\n================ 评估结果汇总 ================")
    print(f" 数据划分   : {args.split}")
    print(f" 整体 P     : {metrics.box.mp:.4f}")
    print(f" 整体 R     : {metrics.box.mr:.4f}")
    print(f" 整体 mAP50 : {metrics.box.map50:.4f}")
    print(f" 整体 mAP   : {metrics.box.map:.4f}")
    print("----------------------------------------------")
    names = model.names
    for i, cls_idx in enumerate(metrics.box.ap_class_index):
        cls_name = names.get(int(cls_idx), str(cls_idx))
        p_i, r_i, ap50_i, ap_i = metrics.box.class_result(i)
        role = "违规未戴" if cls_name == "head" else "合规已戴"
        print(f" [{int(cls_idx)}] {cls_name:<7} ({role}) -> P={p_i:.4f} | R={r_i:.4f} | AP50={ap50_i:.4f} | AP50-95={ap_i:.4f}")
    print("==============================================")


if __name__ == "__main__":
    main()
