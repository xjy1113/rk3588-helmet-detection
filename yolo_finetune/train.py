#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全帽佩戴检测 YOLO 微调训练脚本（面向瑞芯微 Rockchip NPU 端侧部署优化）

默认策略：
- 默认基座模型使用 yolov8n.pt（纯 CNN 无 Attention 算子，瑞芯微 RK3588/RK3576/RK3568/RV1106 全算子硬件加速，INT8 量化最稳）；
- 输入分辨率固定为 imgsz=640，与后续 NPU 静态输入尺度保持一致；
- 自动检测 GPU 架构：对于 GTX 1070 等 Pascal 架构显卡（算力 < 7.0，无 Tensor Core），默认关闭 AMP 防止出现 NaN Loss；
- 训练结束前最后 15 轮关闭 Mosaic 增强 (close_mosaic=15)，提升真实画面边界框回归精度。
"""

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR.parent / "image_data"
DEFAULT_YAML_PATH = PROJECT_DIR / "configs" / "helmet_data.yaml"


def ensure_data_yaml(data_dir: Path, yaml_path: Path) -> Path:
    """确保 YAML 中的 path 指向当前机器真实存在的 image_data 路径"""
    if not data_dir.exists():
        raise FileNotFoundError(f"未找到数据集目录，请确认路径正确: {data_dir}")

    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": data_dir.resolve().as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": {0: "head", 1: "helmet"},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def should_enable_amp(force_amp: str) -> bool:
    """根据显卡算力自动决定是否开启混合精度 (Pascal 如 GTX 1070 默认关闭防 NaN)"""
    if force_amp == "true":
        return True
    if force_amp == "false":
        return False
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if major < 7:
        print(f"[提示] 检测到 Pascal/早期架构显卡 ({gpu_name}, sm_{major}{minor})，自动设置 amp=False 以保证训练数值稳定。")
        return False
    return True


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 安全帽佩戴检测微调训练脚本")
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="预训练权重或断点权重路径（推荐端侧 NPU 使用 yolov8n.pt，RK3588 亦可选 yolo11n.pt）",
    )
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="image_data 数据集目录")
    parser.add_argument("--epochs", type=int, default=100, help="总训练轮数")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像尺寸（建议 640，需为 32 的倍数）")
    parser.add_argument("--batch", type=int, default=16, help="Batch Size（8GB 显存推荐 16，显存不足可改 8）")
    parser.add_argument("--workers", type=int, default=4, help="数据加载线程数（Windows 下若报内存错误可改为 2 或 0）")
    parser.add_argument("--device", type=str, default="0", help="训练设备，如 '0' 或 'cpu'")
    parser.add_argument("--patience", type=int, default=25, help="验证集指标无提升的早停轮数")
    parser.add_argument("--close-mosaic", type=int, default=15, help="最后多少轮关闭 Mosaic 数据增强")
    parser.add_argument(
        "--amp",
        type=str,
        choices=["auto", "true", "false"],
        default="auto",
        help="是否开启 AMP 混合精度（默认 auto：GTX 10 系列自动关闭，RTX 20+ 自动开启）",
    )
    parser.add_argument("--name", type=str, default="helmet_yolov8n", help="实验保存名称")
    parser.add_argument("--resume", action="store_true", help="从上次中断的 last.pt 断点续训")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.resume:
        print(f"=== 从断点恢复训练: {args.model} ===")
        model = YOLO(args.model)
        model.train(resume=True)
        return

    yaml_path = ensure_data_yaml(Path(args.data_dir), DEFAULT_YAML_PATH)
    use_amp = should_enable_amp(args.amp)
    runs_dir = PROJECT_DIR / "runs" / "detect"

    print("=====================================================")
    print(f" 基座模型   : {args.model}")
    print(f" 数据集配置 : {yaml_path}")
    print(f" 分辨率/轮数: imgsz={args.imgsz}, epochs={args.epochs}, batch={args.batch}")
    print(f" 混合精度AMP: {use_amp}")
    print(f" 输出目录   : {runs_dir / args.name}")
    print("=====================================================")

    model = YOLO(args.model)
    results = model.train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        amp=use_amp,
        patience=args.patience,
        close_mosaic=args.close_mosaic,
        cos_lr=True,
        optimizer="auto",
        # 针对工地人头与安全帽的颜色/尺度增强配置
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        project=str(runs_dir),
        name=args.name,
        exist_ok=False,
        plots=True,
        save=True,
    )

    save_dir = Path(results.save_dir)
    print("\n=====================================================")
    print(f"[训练完成] 最优权重已保存至: {save_dir / 'weights' / 'best.pt'}")
    print("下一步建议：")
    print(f"  1. 测试集评估: python evaluate.py --weights \"{save_dir / 'weights' / 'best.pt'}\"")
    print(f"  2. 导出 RKNN 专用 ONNX: python export_rknn_onnx.py --weights \"{save_dir / 'weights' / 'best.pt'}\"")
    print("=====================================================")


if __name__ == "__main__":
    main()
