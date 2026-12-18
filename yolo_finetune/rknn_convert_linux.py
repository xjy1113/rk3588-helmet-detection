#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Linux / Windows WSL2 端 RKNN 模型转换与 INT8 量化脚本（需在安装有 rknn-toolkit2 的 Linux 环境下运行）

使用方法：
1. 在 Windows 训练完成后，先运行 `python check_dataset.py` 和 `python export_rknn_onnx.py`；
2. 将生成的 `outputs/rknn_calib/` 整个文件夹与本脚本 `rknn_convert_linux.py` 一起拷贝到 Ubuntu / WSL2 中；
3. 在 `rknn_calib/` 目录下执行：
   python rknn_convert_linux.py --onnx helmet_rknn_9branch.onnx --platform rk3588 --dtype i8
"""

import argparse
from pathlib import Path

SUPPORTED_PLATFORMS = [
    "rk3588",
    "rk3576",
    "rk3568",
    "rk3566",
    "rk3562",
    "rv1106",
    "rv1103",
    "rv1106b",
    "rv1103b",
]


def main():
    parser = argparse.ArgumentParser(description="将 RKNN 9分支 ONNX 转换为 .rknn 模型（支持 INT8 量化）")
    parser.add_argument("--onnx", type=str, default="./helmet_rknn_9branch.onnx", help="输入的 9 分支 ONNX 路径")
    parser.add_argument(
        "--platform",
        type=str,
        required=True,
        choices=SUPPORTED_PLATFORMS,
        help="目标瑞芯微芯片型号，例如 rk3588 / rk3576 / rk3568 / rv1106",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="i8",
        choices=["i8", "fp"],
        help="量化类型：i8 为 INT8 量化（推荐，RV1106 必选），fp 为 FP16 混合浮点",
    )
    parser.add_argument("--dataset", type=str, default="./dataset.txt", help="INT8 量化校准图片清单路径")
    parser.add_argument("--output", type=str, default="", help="输出 .rknn 文件路径（默认自动按芯片与精度命名）")
    args = parser.parse_args()

    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise SystemExit(
            "[错误] 当前环境未安装 rknn-toolkit2！请在 Linux x86_64 或 Windows WSL2 (Ubuntu) 环境中安装后运行本脚本。\n"
            "官方仓库: https://github.com/airockchip/rknn-toolkit2"
        ) from exc

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        raise FileNotFoundError(f"未找到 ONNX 文件: {onnx_path}")

    do_quant = (args.dtype == "i8")
    if do_quant and not Path(args.dataset).exists():
        raise FileNotFoundError(f"开启 INT8 量化但未找到校准集文件: {args.dataset}")

    out_rknn = args.output or f"./helmet_{args.platform}_{args.dtype}.rknn"

    rknn = RKNN(verbose=False)

    print(f"--> [1/4] 配置 RKNN 参数 (target_platform={args.platform}, quant={do_quant})")
    # YOLO 输入归一化为 [0, 1]，对应 mean=[0,0,0], std=[255,255,255]，板端直接喂 RGB uint8 即可由 NPU 硬件完成归一化
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform=args.platform,
    )

    print(f"--> [2/4] 加载 ONNX 模型: {onnx_path}")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"加载 ONNX 失败，错误码: {ret}")

    print("--> [3/4] 构建并量化 RKNN 模型...")
    ret = rknn.build(do_quantization=do_quant, dataset=args.dataset if do_quant else None)
    if ret != 0:
        raise RuntimeError(f"构建 RKNN 失败，错误码: {ret}")

    print(f"--> [4/4] 导出 RKNN 文件: {out_rknn}")
    ret = rknn.export_rknn(out_rknn)
    if ret != 0:
        raise RuntimeError(f"导出 RKNN 失败，错误码: {ret}")

    rknn.release()
    print(f"\n[成功] 已生成端侧部署模型: {out_rknn}")
    print("上板部署提示（对应 rknn_model_zoo/examples/yolov8）：")
    print("  1. 修改 cpp/postprocess.h 中的 `#define OBJ_CLASS_NUM 2` 后重新运行 build-linux.sh 编译；")
    print("  2. 将标签文件替换为 helmet_2_labels_list.txt（第 1 行 head，第 2 行 helmet）；")
    print("  3. 告警判定：检测到 class_id == 0 (head) 即代表存在未佩戴安全帽人员！")


if __name__ == "__main__":
    main()
