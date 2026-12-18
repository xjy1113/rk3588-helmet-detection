#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RK3588 AI 盒子真机 NPU 硬件推理速度横评脚本（请在 RK3588 开发板 / AI 盒子上运行）

为什么必须在真机上测速？
- WSL2 PC 上的 rknn-toolkit2 运行的是 x86 CPU 软件仿真器（每帧 ~225ms 只是电脑 CPU 模拟定点电路的时间，无法反映 NPU 硬件速度）。
- 本脚本直接调用板端 RK3588 的 3 核 6 TOPS NPU 硬件 (RKNNLite / librknnrt 2.3.2)，实测对比各量化策略 (.rknn) 的：
  1. 单核纯 NPU 推理延迟 (ms) & 单核 FPS (NPU_CORE_0)
  2. 三核协同单流最低延迟 (ms) & 单流峰值 FPS (NPU_CORE_0_1_2)
  3. 三核 3 线程多路并发总吞吐 FPS (Core0 + Core1 + Core2 同时满载，模拟 AI 盒子接多路监控摄像头)
"""

import argparse
import threading
import time
from pathlib import Path

import numpy as np


def bench_single_instance(rknn_path: Path, core_mask: int, warmup: int = 20, loops: int = 200, inp: np.ndarray = None):
    from rknnlite.api import RKNNLite

    lite = RKNNLite(verbose=False)
    ret = lite.load_rknn(str(rknn_path))
    if ret != 0:
        raise RuntimeError(f"load_rknn 失败 ({rknn_path.name}): {ret}")
    ret = lite.init_runtime(core_mask=core_mask)
    if ret != 0:
        raise RuntimeError(f"init_runtime 失败 ({rknn_path.name}): {ret}")

    for _ in range(warmup):
        lite.inference(inputs=[inp])

    latencies_ms = []
    t_start = time.perf_counter()
    for _ in range(loops):
        t0 = time.perf_counter()
        lite.inference(inputs=[inp])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - t_start

    lite.release()
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = loops / total_sec
    return mean_ms, p95_ms, fps


def bench_3core_concurrent(rknn_path: Path, warmup: int = 15, loops_per_core: int = 150, inp: np.ndarray = None) -> float:
    """开启 3 个独立线程分别绑定 NPU Core 0 / Core 1 / Core 2，测试 AI 盒子多路视频流满载总吞吐 FPS"""
    from rknnlite.api import RKNNLite

    cores = [RKNNLite.NPU_CORE_0, RKNNLite.NPU_CORE_1, RKNNLite.NPU_CORE_2]
    instances = []
    for mask in cores:
        lite = RKNNLite(verbose=False)
        if lite.load_rknn(str(rknn_path)) != 0 or lite.init_runtime(core_mask=mask) != 0:
            raise RuntimeError(f"三核并发初始化失败: {rknn_path.name}")
        for _ in range(warmup):
            lite.inference(inputs=[inp])
        instances.append(lite)

    barrier = threading.Barrier(3)

    def worker(inst):
        local_in = inp.copy()
        barrier.wait()
        for _ in range(loops_per_core):
            inst.inference(inputs=[local_in])

    threads = [threading.Thread(target=worker, args=(inst,)) for inst in instances]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    elapsed = time.perf_counter() - t0

    for inst in instances:
        inst.release()

    total_frames = loops_per_core * 3
    return total_frames / elapsed


def main():
    parser = argparse.ArgumentParser(description="RK3588 AI Box 真机 NPU 硬件推理速度横评")
    parser.add_argument("--model-dir", type=str, default=".", help="存放 .rknn 模型的目录")
    parser.add_argument("--img", type=str, default="", help="可选：测试图片路径（不传则自动生成 640x640 RGB 测试帧）")
    parser.add_argument("--loops", type=int, default=200, help="每个模型循环测速次数（默认 200 帧）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入图像分辨率")
    args = parser.parse_args()

    try:
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise SystemExit(
            "[提示] 板端当前 Python 环境尚未安装 rknn-toolkit-lite2！\n"
            "请在 RK3588 终端执行以下命令一键安装（仅数 MB）：\n"
            "  pip3 install rknn-toolkit-lite2==2.3.2 -i https://pypi.tuna.tsinghua.edu.cn/simple"
        ) from exc

    model_dir = Path(args.model_dir).resolve()
    rknn_files = sorted(model_dir.glob("*.rknn"))
    if not rknn_files:
        raise FileNotFoundError(f"在目录 {model_dir} 下未找到任何 .rknn 文件！")

    # 构造 4D NHWC uint8 输入张量 [1, 640, 640, 3]
    if args.img and Path(args.img).exists():
        import cv2

        bgr = cv2.imread(args.img)
        bgr = cv2.resize(bgr, (args.imgsz, args.imgsz))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = np.expand_dims(rgb, axis=0)
    else:
        rng = np.random.default_rng(42)
        inp = rng.integers(0, 256, size=(1, args.imgsz, args.imgsz, 3), dtype=np.uint8)

    print(f"=== RK3588 真机 NPU 硬件测速开始 (输入尺寸: 1x{args.imgsz}x{args.imgsz}x3, 每个模式循环 {args.loops} 帧) ===\n")
    header = (
        f"{'模型文件':<30} | {'体积(MB)':<8} | {'单核延迟(ms)':<12} | {'单核P95(ms)':<11} | "
        f"{'单核FPS':<8} | {'三核联动延迟':<12} | {'三核联动FPS':<11} | {'3路并发总FPS'}"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for fpath in rknn_files:
        size_mb = fpath.stat().st_size / (1024 * 1024)
        c1_ms, c1_p95, c1_fps = bench_single_instance(fpath, RKNNLite.NPU_CORE_0, loops=args.loops, inp=inp)
        c3_ms, _, c3_fps = bench_single_instance(fpath, RKNNLite.NPU_CORE_0_1_2, loops=args.loops, inp=inp)
        multi_fps = bench_3core_concurrent(fpath, loops_per_core=max(100, args.loops // 2), inp=inp)

        print(
            f"{fpath.name:<30} | {size_mb:<8.2f} | {c1_ms:<12.2f} | {c1_p95:<11.2f} | "
            f"{c1_fps:<8.1f} | {c3_ms:<12.2f} | {c3_fps:<11.1f} | {multi_fps:.1f} FPS"
        )

    print("=" * len(header))
    print("注：建议同时在板端另一窗口运行 `sudo watch -n 0.5 cat /sys/kernel/debug/rknpu/load` 观察三核 NPU 硬件负载率。")


if __name__ == "__main__":
    main()
