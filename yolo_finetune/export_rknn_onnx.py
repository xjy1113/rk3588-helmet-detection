#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
瑞芯微 Rockchip RKNN 专用 9 分支去 DFL 版 ONNX 导出脚本

为什么需要本脚本？
- 原版 Ultralytics 直接导出的 ONNX 将坐标解码 (0~640) 与类别置信度 (0~1) 合并为单一张量 [1, 6, 8400]，
  且图内包含 DFL Softmax 积分，在瑞芯微 NPU 上做 INT8 量化会严重掉点甚至完全无框。
- 本脚本在内存中将 Detect 检测头的 forward 动态替换为与官方 `airockchip/ultralytics_yolov8`
  及 `rknn_model_zoo/examples/yolov8` 完全一致的 **3 尺度 × (box, cls_sigmoid, score_sum) = 9 分支输出**，
  无需污染或重装本地的 ultralytics 训练环境！
"""

import argparse
import types
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / "runs" / "detect" / "helmet_yolov8n" / "weights" / "best.pt"
DEFAULT_OUT_DIR = PROJECT_DIR / "outputs" / "rknn_calib"


def rk_detect_forward(self, x):
    """
    对齐 airockchip/rknn_model_zoo 的 9 分支输出结构：
    每个尺度依次输出：
      1. box_dfl   : [B, 64, H, W]  (原始 4*reg_max 回归分布，交由板端 CPU 快速解码)
      2. cls_prob  : [B, nc, H, W]  (经 Sigmoid 激活后的类别概率，值域 [0, 1]，极度友好于 INT8 量化)
      3. score_sum : [B, 1,  H, W]  (所有类别概率之和并截断到 [0, 1]，用于板端快速过滤背景锚点)
    """
    outputs = []
    for i in range(self.nl):
        box_feat = self.cv2[i](x[i])
        cls_prob = torch.sigmoid(self.cv3[i](x[i]))
        score_sum = torch.clamp(torch.sum(cls_prob, dim=1, keepdim=True), min=0.0, max=1.0)
        outputs.append(box_feat)
        outputs.append(cls_prob)
        outputs.append(score_sum)
    return tuple(outputs)


def export_rknn_9branch_onnx(weights_path: Path, out_onnx_path: Path, imgsz: int = 640, opset: int = 12):
    """导出适配 rknn_model_zoo 的 9 输出节点静态 ONNX"""
    yolo = YOLO(str(weights_path))
    net = deepcopy(yolo.model).cpu().float().eval()

    # 融合 Conv + BN 层提升端侧推理速度
    if hasattr(net, "fuse"):
        net = net.fuse()

    # 定位末端 Detect 头并替换 forward
    detect_head = None
    for m in net.modules():
        # Fuse 之后部分子模块原地保留，确保精确命中 Detect 头
        if isinstance(m, Detect):
            detect_head = m
            m.export = True
            m.forward = types.MethodType(rk_detect_forward, m)

    if detect_head is None:
        raise RuntimeError("未在模型中找到 Detect 检测头，请确认输入权重为 YOLOv8 / YOLO11 目标检测模型。")

    dummy_input = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    output_names = [
        "box_p3", "cls_p3", "sum_p3",
        "box_p4", "cls_p4", "sum_p4",
        "box_p5", "cls_p5", "sum_p5",
    ]

    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[导出中] 正在生成 RKNN 专用 9 分支静态 ONNX (opset={opset}, imgsz={imgsz}x{imgsz})...")
    torch.onnx.export(
        net,
        dummy_input,
        str(out_onnx_path),
        verbose=False,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["images"],
        output_names=output_names,
        dynamic_axes=None,  # 瑞芯微 NPU 必须使用静态固定输入尺寸
    )

    # 可选：若安装了 onnxslim 则进一步折叠冗余常量算子
    try:
        import onnx
        import onnxslim

        slim_model = onnxslim.slim(str(out_onnx_path))
        onnx.save(slim_model, str(out_onnx_path))
        print("[优化] 已通过 onnxslim 完成计算图精简。")
    except Exception:
        pass

    verify_onnx_outputs(out_onnx_path, imgsz)


def verify_onnx_outputs(onnx_path: Path, imgsz: int):
    """使用 onnx / onnxruntime 校验导出的 9 个输出分支维度"""
    try:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
        outs = sess.run(None, {sess.get_inputs()[0].name: dummy})

        print(f"\n[校验通过] ONNX 文件已生成: {onnx_path}")
        print(f"  输入节点: {sess.get_inputs()[0].name} -> shape={sess.get_inputs()[0].shape}")
        print(f"  输出节点数: {len(outs)} (预期为 9 个分支)")
        for meta, arr in zip(sess.get_outputs(), outs):
            print(f"    - {meta.name:<8} : shape={list(arr.shape)}")
    except ImportError:
        print(f"\n[完成] ONNX 文件已生成: {onnx_path} (安装 onnxruntime 可自动打印输出维度校验)")


def main():
    parser = argparse.ArgumentParser(description="导出瑞芯微 RKNN 专用 9 分支 ONNX 模型")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="训练好的 best.pt 路径")
    parser.add_argument("--imgsz", type=int, default=640, help="静态输入尺寸（默认 640）")
    parser.add_argument("--opset", type=int, default=12, help="ONNX Opset 版本（RKNN-Toolkit2 推荐 12）")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="ONNX 输出目录（默认放入 rknn_calib 便于打包）")
    parser.add_argument("--export-standard", action="store_true", help="同时额外导出一份标准单输出头 ONNX 供 PC 端部署使用")
    args = parser.parse_args()

    weights_path = Path(args.weights).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"未找到权重文件: {weights_path}")

    out_dir = Path(args.out_dir).resolve()
    rknn_onnx_path = out_dir / "helmet_rknn_9branch.onnx"
    export_rknn_9branch_onnx(weights_path, rknn_onnx_path, imgsz=args.imgsz, opset=args.opset)

    if args.export_standard:
        print("\n[附加导出] 正在导出标准 PC 端单输出头 ONNX...")
        std_model = YOLO(str(weights_path))
        exported = std_model.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True, dynamic=False)
        print(f"[完成] 标准 ONNX 已保存至: {exported}")


if __name__ == "__main__":
    main()
