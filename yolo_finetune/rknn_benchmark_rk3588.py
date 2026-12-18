#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
瑞芯微 RK3588 多量化策略 PC 仿真自动横评脚本（在 WSL2 / Ubuntu Linux 的 rknn-toolkit2 环境中运行）

对比策略矩阵（全部基于同一份 9 分支 FP32 ONNX 母本与 706 张独立 test 测试集）：
  0. [可选基准] ONNX_FP32       : ONNXRuntime FP32 原始浮点精度（验证后处理对齐基准）
  1. [浮点无损] RKNN_FP16       : RK3588 NPU FP16 不量化（do_quantization=False，测试 NPU 图优化上限）
  2. [量化策略1] INT8_normal    : w8a8 逐通道量化 + normal 算法（默认最快）
  3. [量化策略2] INT8_kl        : w8a8 逐通道量化 + kl_divergence（KL 散度截断优化）
  4. [量化策略3] INT8_mmse      : w8a8 逐通道量化 + mmse（最小均方误差迭代搜索）

输出产物（保存在 outputs/rknn_rk3588_models/）：
  - 各策略对应的 `.rknn` 模型文件（可直接择优拷入 RK3588 开发板上板实测帧率！）
  - 输出层余弦相似度（Cosine Similarity，通过 rknn.accuracy_analysis 自动分析）
  - 独立 test 测试集上的整体 mAP50、mAP50-95 及 head(未戴)/helmet(已戴) 分类 AP50 排行榜报告
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_ONNX = PROJECT_DIR / "outputs" / "rknn_calib" / "helmet_rknn_9branch.onnx"
DEFAULT_CALIB_DIR = PROJECT_DIR / "outputs" / "rknn_calib" / "images"
DEFAULT_TEST_DIR = PROJECT_DIR.parent / "image_data" / "test"
DEFAULT_OUT_DIR = PROJECT_DIR / "outputs" / "rknn_rk3588_models"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_NAMES = {0: "head", 1: "helmet"}
STRIDES = [8, 16, 32]


# ===================== 1. 预处理与 9 分支 DFL 后处理 =====================

def letterbox_rgb(img_bgr: np.ndarray, new_size: int = 640):
    """与 Ultralytics 完全一致的等比例缩放 + (114,114,114) 灰边填充 + BGR转RGB"""
    h0, w0 = img_bgr.shape[:2]
    r = min(new_size / h0, new_size / w0)
    new_w, new_h = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (new_size - new_w) / 2.0, (new_size - new_h) / 2.0

    if (w0, h0) != (new_w, new_h):
        resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_bgr

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded_bgr = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
    return padded_rgb, r, left, top, w0, h0


def softmax_dfl(box_tensor: np.ndarray) -> np.ndarray:
    """
    将 [1, 64, H, W] 的 DFL 原始分布解码为 [4, H, W] 的网格距离偏移 (lt_x, lt_y, rb_x, rb_y)
    """
    _, _, gh, gw = box_tensor.shape
    x = box_tensor.reshape(4, 16, gh, gw)
    x_max = np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x - x_max)
    prob = exp_x / np.sum(exp_x, axis=1, keepdims=True)
    bins = np.arange(16, dtype=np.float32).reshape(1, 16, 1, 1)
    return np.sum(prob * bins, axis=1)


def decode_9branch_outputs(
    outputs: list,
    ratio: float,
    pad_left: int,
    pad_top: int,
    orig_w: int,
    orig_h: int,
    conf_thres: float = 0.001,
    iou_thres: float = 0.70,
    max_det: int = 300,
) -> np.ndarray:
    """
    解码 9 分支输出 (box_p3, cls_p3, sum_p3, box_p4, cls_p4, sum_p4, box_p5, cls_p5, sum_p5)
    返回形状为 (N, 6) 的预测数组: [x1, y1, x2, y2, conf, cls_id]（原图像素坐标）
    """
    all_boxes = []
    all_scores = []
    all_clss = []

    for idx, stride in enumerate(STRIDES):
        box_feat = outputs[idx * 3 + 0]
        cls_prob = outputs[idx * 3 + 1]
        sum_prob = outputs[idx * 3 + 2]

        # 兼容部分 RKNN 版本返回 NHWC 布局的情况，统一转为 NCHW
        if box_feat.ndim == 4 and box_feat.shape[-1] == 64 and box_feat.shape[1] != 64:
            box_feat = np.transpose(box_feat, (0, 3, 1, 2))
            cls_prob = np.transpose(cls_prob, (0, 3, 1, 2))
            sum_prob = np.transpose(sum_prob, (0, 3, 1, 2))

        _, nc, gh, gw = cls_prob.shape

        # 利用 score_sum 快速跳过整张图上完全无目标的背景网格
        if np.max(sum_prob) < conf_thres:
            continue

        dist = softmax_dfl(box_feat)  # (4, gh, gw)
        grid_y, grid_x = np.meshgrid(np.arange(gh, dtype=np.float32) + 0.5, np.arange(gw, dtype=np.float32) + 0.5, indexing="ij")

        x1 = (grid_x - dist[0]) * stride
        y1 = (grid_y - dist[1]) * stride
        x2 = (grid_x + dist[2]) * stride
        y2 = (grid_y + dist[3]) * stride

        boxes_grid = np.stack([x1, y1, x2, y2], axis=-1).reshape(-1, 4)
        scores_grid = cls_prob[0].transpose(1, 2, 0).reshape(-1, nc)

        # 多标签展开 (与 Ultralytics model.val() 的 multi_label=True 对齐)
        anchor_idx, cls_idx = np.where(scores_grid >= conf_thres)
        if len(anchor_idx) == 0:
            continue

        all_boxes.append(boxes_grid[anchor_idx])
        all_scores.append(scores_grid[anchor_idx, cls_idx])
        all_clss.append(cls_idx)

    if not all_boxes:
        return np.zeros((0, 6), dtype=np.float32)

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    clss = np.concatenate(all_clss, axis=0)

    # 按类别偏移执行 Class-aware NMS
    max_wh = 7680.0
    offset_boxes = boxes + (clss[:, None].astype(np.float32) * max_wh)
    keep = nms_numpy(offset_boxes, scores, iou_thres=iou_thres, max_det=max_det)

    boxes = boxes[keep]
    scores = scores[keep]
    clss = clss[keep]

    # 还原回原图坐标并裁剪边界
    boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_left) / ratio, 0.0, float(orig_w))
    boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_top) / ratio, 0.0, float(orig_h))

    return np.concatenate([boxes, scores[:, None], clss[:, None].astype(np.float32)], axis=1)


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float, max_det: int = 300) -> list:
    order = scores.argsort()[::-1]
    if len(order) > 30000:
        order = order[:30000]

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if len(keep) >= max_det or order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        order = rest[iou <= iou_thres]

    return keep


# ===================== 2. COCO / Ultralytics mAP 计算 =====================

def box_iou_matrix(box1: np.ndarray, box2: np.ndarray) -> np.ndarray:
    """计算 (M, 4) 与 (N, 4) 的 IoU 矩阵 -> (M, N)"""
    lt = np.maximum(box1[:, None, :2], box2[None, :, :2])
    rb = np.minimum(box1[:, None, 2:], box2[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-7)


def match_predictions_to_gt(preds: np.ndarray, gts: np.ndarray, iouv: np.ndarray) -> np.ndarray:
    """
    preds: (N, 6) [x1, y1, x2, y2, conf, cls]
    gts  : (M, 5) [cls, x1, y1, x2, y2]
    返回 : (N, 10) bool 矩阵
    """
    correct = np.zeros((len(preds), len(iouv)), dtype=bool)
    if len(preds) == 0 or len(gts) == 0:
        return correct

    iou = box_iou_matrix(gts[:, 1:5], preds[:, :4])
    same_cls = (gts[:, 0:1] == preds[None, :, 5])
    iou = iou * same_cls

    for j, thr in enumerate(iouv):
        matches = np.argwhere(iou >= thr)
        if len(matches) == 0:
            continue
        if len(matches) > 1:
            scores = iou[matches[:, 0], matches[:, 1]]
            matches = matches[scores.argsort()[::-1]]
            _, u_pred = np.unique(matches[:, 1], return_index=True)
            matches = matches[np.sort(u_pred)]
            _, u_gt = np.unique(matches[:, 0], return_index=True)
            matches = matches[np.sort(u_gt)]
        correct[matches[:, 1], j] = True
    return correct


def compute_dataset_map(stats_list: list) -> dict:
    """计算 101 点插值 AP50 与 AP50-95（与 Ultralytics 评估标准严格对齐）"""
    if not stats_list:
        return {"map50": 0.0, "map50_95": 0.0, "head_ap50": 0.0, "helmet_ap50": 0.0}

    tp = np.concatenate([s[0] for s in stats_list], axis=0)
    conf = np.concatenate([s[1] for s in stats_list], axis=0)
    pred_cls = np.concatenate([s[2] for s in stats_list], axis=0)
    target_cls = np.concatenate([s[3] for s in stats_list], axis=0)

    if len(tp) == 0:
        return {"map50": 0.0, "map50_95": 0.0, "head_ap50": 0.0, "helmet_ap50": 0.0}

    order = np.argsort(-conf)
    tp, conf, pred_cls = tp[order], conf[order], pred_cls[order]

    ap_matrix = np.zeros((2, tp.shape[1]), dtype=np.float64)
    x_interp = np.linspace(0, 1, 101)

    for c in (0, 1):
        n_gt = int((target_cls == c).sum())
        mask = (pred_cls == c)
        if n_gt == 0 or mask.sum() == 0:
            continue
        tpc = tp[mask].cumsum(0)
        fpc = (1 - tp[mask]).cumsum(0)
        recall = tpc / (n_gt + 1e-16)
        precision = tpc / (tpc + fpc + 1e-16)

        for j in range(tp.shape[1]):
            mrec = np.concatenate(([0.0], recall[:, j], [1.0]))
            mpre = np.concatenate(([1.0], precision[:, j], [0.0]))
            mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
            ap_matrix[c, j] = np.trapz(np.interp(x_interp, mrec, mpre), x_interp)

    return {
        "map50": float(ap_matrix[:, 0].mean()),
        "map50_95": float(ap_matrix.mean()),
        "head_ap50": float(ap_matrix[0, 0]),
        "head_ap50_95": float(ap_matrix[0].mean()),
        "helmet_ap50": float(ap_matrix[1, 0]),
        "helmet_ap50_95": float(ap_matrix[1].mean()),
    }


def load_test_samples(test_dir: Path, max_images: int = 0) -> list:
    img_dir = test_dir / "images"
    lbl_dir = test_dir / "labels"
    imgs = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    if max_images > 0:
        imgs = imgs[:max_images]

    samples = []
    for img_path in imgs:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        raw_boxes = []
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    raw_boxes.append([float(x) for x in parts])
        samples.append((img_path, np.array(raw_boxes, dtype=np.float32) if raw_boxes else np.zeros((0, 5), dtype=np.float32)))
    return samples


def evaluate_runner(infer_fn, samples: list, imgsz: int, tag: str) -> dict:
    iouv = np.linspace(0.5, 0.95, 10)
    stats = []
    t0 = time.time()

    for idx, (img_path, yolo_gt) in enumerate(samples, 1):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        padded_rgb, r, left, top, w0, h0 = letterbox_rgb(img_bgr, imgsz)
        outputs = infer_fn(padded_rgb)
        preds = decode_9branch_outputs(outputs, r, left, top, w0, h0, conf_thres=0.001, iou_thres=0.70)

        if len(yolo_gt) > 0:
            gt_xyxy = np.zeros_like(yolo_gt)
            gt_xyxy[:, 0] = yolo_gt[:, 0]
            gt_xyxy[:, 1] = (yolo_gt[:, 1] - yolo_gt[:, 3] / 2.0) * w0
            gt_xyxy[:, 2] = (yolo_gt[:, 2] - yolo_gt[:, 4] / 2.0) * h0
            gt_xyxy[:, 3] = (yolo_gt[:, 1] + yolo_gt[:, 3] / 2.0) * w0
            gt_xyxy[:, 4] = (yolo_gt[:, 2] + yolo_gt[:, 4] / 2.0) * h0
        else:
            gt_xyxy = np.zeros((0, 5), dtype=np.float32)

        correct = match_predictions_to_gt(preds, gt_xyxy, iouv)
        stats.append((correct, preds[:, 4], preds[:, 5], gt_xyxy[:, 0]))

        if idx % 100 == 0 or idx == len(samples):
            elapsed = time.time() - t0
            print(f"    [{tag}] 评测进度: {idx}/{len(samples)} ({elapsed:.1f}s)")

    res = compute_dataset_map(stats)
    res["eval_seconds"] = round(time.time() - t0, 2)
    return res


# ===================== 3. RK3588 多量化策略构建与精度分析 =====================

def prepare_linux_calib_txt(calib_img_dir: Path, out_dir: Path, mmse_count: int = 50) -> tuple:
    """生成带 Linux 绝对路径且严格使用 LF 换行的校准清单，杜绝 WSL2 下的路径与 CRLF 报错"""
    imgs = sorted([p.resolve() for p in calib_img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    if not imgs:
        raise FileNotFoundError(f"未找到校准集图片，请先运行 check_dataset.py: {calib_img_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    full_txt = out_dir / "calib_full_linux.txt"
    full_txt.write_text("\n".join(p.as_posix() for p in imgs) + "\n", encoding="utf-8")

    # MMSE 算法迭代极耗时，官方手册推荐 30~50 张代表性图片即可达到极佳收敛且大幅缩短构建时间
    step = max(1, len(imgs) // mmse_count)
    mmse_imgs = imgs[::step][:mmse_count]
    mmse_txt = out_dir / f"calib_mmse_{len(mmse_imgs)}_linux.txt"
    mmse_txt.write_text("\n".join(p.as_posix() for p in mmse_imgs) + "\n", encoding="utf-8")

    # 准备一张 letterbox 后的 640x640 测试图供 accuracy_analysis 计算逐层余弦相似度
    sample_bgr = cv2.imread(str(imgs[0]))
    sample_rgb, *_ = letterbox_rgb(sample_bgr, 640)
    analysis_img = out_dir / "analysis_sample_640.jpg"
    cv2.imwrite(str(analysis_img), cv2.cvtColor(sample_rgb, cv2.COLOR_RGB2BGR))

    return full_txt, mmse_txt, analysis_img


def parse_overall_cosine_sim(analysis_dir: Path) -> str:
    """从 rknn.accuracy_analysis 生成的 error_analysis.txt 中提取输出层平均余弦相似度"""
    err_txt = analysis_dir / "error_analysis.txt"
    if not err_txt.exists():
        return "N/A"
    sims = []
    for line in err_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        line_s = line.strip()
        if not line_s or line_s.startswith("#") or "layer_name" in line_s:
            continue
        parts = line_s.split()
        # 末列或倒数第二列通常为 entire/single cosine similarity (0.9xxx ~ 1.0000)
        vals = []
        for token in parts[1:]:
            try:
                v = float(token)
                if -1.0 <= v <= 1.0001:
                    vals.append(v)
            except ValueError:
                continue
        if vals:
            sims.append(vals[0])
    if not sims:
        return "见报告"
    # 取最后 9 个输出层分支的均值与全网最低层相似度
    tail_mean = float(np.mean(sims[-9:])) if len(sims) >= 9 else float(np.mean(sims))
    min_sim = float(np.min(sims))
    return f"输出均值={tail_mean:.5f} (最低层={min_sim:.5f})"


def run_rknn_strategy(
    name: str,
    onnx_path: Path,
    out_dir: Path,
    do_quant: bool,
    quant_algo: str,
    calib_txt: Path,
    analysis_img: Path,
    samples: list,
    imgsz: int,
    auto_hybrid: bool = False,
) -> dict:
    from rknn.api import RKNN

    rknn_file = out_dir / f"helmet_rk3588_{name}.rknn"
    print(f"\n==================== 正在构建策略: {name} ====================")
    t_build_start = time.time()

    rknn = RKNN(verbose=False)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3588",
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm=quant_algo,
        quantized_method="channel",
        optimization_level=3,
    )

    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"[{name}] load_onnx 失败: {ret}")

    build_kwargs = {"do_quantization": do_quant, "dataset": str(calib_txt) if do_quant else None}
    if auto_hybrid:
        build_kwargs["auto_hybrid"] = True
    ret = rknn.build(**build_kwargs)
    if ret != 0:
        raise RuntimeError(f"[{name}] build 失败: {ret}")

    ret = rknn.export_rknn(str(rknn_file))
    if ret != 0:
        raise RuntimeError(f"[{name}] export_rknn 失败: {ret}")
    build_sec = round(time.time() - t_build_start, 2)
    size_mb = round(rknn_file.stat().st_size / (1024 * 1024), 2)
    print(f"  [构建完成] 耗时: {build_sec}s | 模型大小: {size_mb} MB | 路径: {rknn_file.name}")

    # 逐层量化余弦相似度分析（PC 仿真对比 FP32）
    cos_summary = "FP16参考"
    if do_quant:
        ana_dir = out_dir / f"analysis_{name}"
        try:
            rknn.accuracy_analysis(inputs=[str(analysis_img)], output_dir=str(ana_dir))
            cos_summary = parse_overall_cosine_sim(ana_dir)
            print(f"  [逐层误差分析] {cos_summary} (详单: {ana_dir / 'error_analysis.txt'})")
        except Exception as e:
            cos_summary = f"跳过({e})"

    # 初始化 PC 端 RK3588 NPU 硬件位级仿真器进行测试集 mAP 评估
    ret = rknn.init_runtime()
    if ret != 0:
        raise RuntimeError(f"[{name}] init_runtime (PC 仿真器) 失败: {ret}")

    def rknn_infer(rgb_640: np.ndarray):
        inp_4d = np.expand_dims(rgb_640, axis=0)
        try:
            return rknn.inference(inputs=[inp_4d], data_format=["nhwc"])
        except Exception:
            return rknn.inference(inputs=[rgb_640])

    metrics = evaluate_runner(rknn_infer, samples, imgsz=imgsz, tag=name)
    rknn.release()

    metrics.update(
        {
            "strategy": name,
            "rknn_file": rknn_file.name,
            "size_mb": size_mb,
            "build_seconds": build_sec,
            "cosine_similarity": cos_summary,
        }
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="RK3588 多量化策略 PC 端仿真横评工具 (WSL2 / Linux)")
    parser.add_argument("--onnx", type=str, default=str(DEFAULT_ONNX), help="9 分支 FP32 ONNX 路径")
    parser.add_argument("--calib-dir", type=str, default=str(DEFAULT_CALIB_DIR), help="校准集图片目录")
    parser.add_argument("--test-dir", type=str, default=str(DEFAULT_TEST_DIR), help="test 测试集根目录")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR), help="RKNN 模型与横评报告输出目录")
    parser.add_argument(
        "--strategies",
        type=str,
        default="fp16,i8_normal,i8_kl,i8_hybrid,i8_mmse",
        help="要对比的策略列表，逗号分隔，可选: fp16,i8_normal,i8_kl,i8_hybrid,i8_mmse",
    )
    parser.add_argument("--mmse-calib-num", type=int, default=50, help="MMSE 策略使用的校准图数量（默认 50 张以控制耗时）")
    parser.add_argument("--max-test-images", type=int, default=0, help="评测图片上限（0 表示跑满全部 706 张 test 集）")
    parser.add_argument("--skip-onnx-baseline", action="store_true", help="跳过 ONNXRuntime FP32 基准评测")
    parser.add_argument("--imgsz", type=int, default=640, help="模型静态输入尺寸")
    args = parser.parse_args()

    onnx_path = Path(args.onnx).resolve()
    if not onnx_path.exists():
        raise FileNotFoundError(f"未找到 9 分支 ONNX 文件，请先运行 export_rknn_onnx.py: {onnx_path}")

    try:
        import rknn.api  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "[错误] 当前 Python 环境未安装 rknn-toolkit2！\n"
            "请切换到您的 WSL2 (Ubuntu) 环境安装 rknn-toolkit2 后执行本脚本。"
        ) from exc

    out_dir = Path(args.out_dir).resolve()
    full_calib_txt, mmse_calib_txt, analysis_img = prepare_linux_calib_txt(
        Path(args.calib_dir).resolve(), out_dir, mmse_count=args.mmse_calib_num
    )
    samples = load_test_samples(Path(args.test_dir).resolve(), max_images=args.max_test_images)
    print(f"=== 已加载 test 测试集: {len(samples)} 张图片 | 目标平台: RK3588 ===")

    all_results = []

    # 0. 可选：先跑一遍 ONNXRuntime FP32，验证 9 分支后处理与 PyTorch FP32 基准完全一致
    if not args.skip_onnx_baseline:
        try:
            import onnxruntime as ort

            print("\n==================== 正在评测基准: ONNX_FP32 ====================")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            in_name = sess.get_inputs()[0].name

            def ort_infer(rgb_640: np.ndarray):
                blob = rgb_640.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
                return sess.run(None, {in_name: blob})

            ort_res = evaluate_runner(ort_infer, samples, imgsz=args.imgsz, tag="ONNX_FP32")
            ort_res.update(
                {
                    "strategy": "onnx_fp32",
                    "rknn_file": onnx_path.name,
                    "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
                    "build_seconds": 0.0,
                    "cosine_similarity": "1.00000 (基准)",
                }
            )
            all_results.append(ort_res)
        except ImportError:
            print("[提示] WSL2 环境未安装 onnxruntime，跳过 ONNX_FP32 对照，直接评测 RKNN 策略。")

    strategy_defs = {
        "fp16": (False, "normal", full_calib_txt, False),
        "i8_normal": (True, "normal", full_calib_txt, False),
        "i8_kl": (True, "kl_divergence", full_calib_txt, False),
        "i8_hybrid": (True, "normal", full_calib_txt, True),
        "i8_mmse": (True, "mmse", mmse_calib_txt, False),
    }

    requested = [s.strip() for s in args.strategies.split(",") if s.strip()]
    for st in requested:
        if st not in strategy_defs:
            print(f"[警告] 未知策略 `{st}`，已跳过。")
            continue
        do_q, algo, c_txt, use_hybrid = strategy_defs[st]
        res = run_rknn_strategy(
            st, onnx_path, out_dir, do_q, algo, c_txt, analysis_img, samples, args.imgsz, auto_hybrid=use_hybrid
        )
        all_results.append(res)

    # 输出排行榜与 Markdown 报告
    base_map50 = all_results[0]["map50"] if all_results else 0.9669
    lines = [
        "# RK3588 多量化策略 PC 仿真精度横评报告\n",
        f"- 测试集样本数：`{len(samples)}` 张 (`image_data/test`)",
        f"- 输入母本：`{onnx_path.name}` (`FP32`, `640x640`, 9 分支去 DFL 结构)\n",
        "| 策略名称 | 模型文件 | 体积 (MB) | 构建耗时 | mAP@0.5 | ΔmAP@0.5 | mAP@0.5:0.95 | head AP50 (未戴) | helmet AP50 (已戴) | 逐层余弦相似度 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    print("\n" + "=" * 118)
    print(f"{'策略名称':<12} | {'体积(MB)':<8} | {'mAP50':<8} | {'ΔmAP50':<8} | {'mAP50-95':<9} | {'head_AP50':<9} | {'helmet_AP50':<11} | {'余弦相似度'}")
    print("-" * 118)
    for r in all_results:
        diff = r["map50"] - base_map50
        print(
            f"{r['strategy']:<12} | {r['size_mb']:<8.2f} | {r['map50']:<8.4f} | {diff:+8.4f} | "
            f"{r['map50_95']:<9.4f} | {r['head_ap50']:<9.4f} | {r['helmet_ap50']:<11.4f} | {r['cosine_similarity']}"
        )
        lines.append(
            f"| **{r['strategy']}** | `{r['rknn_file']}` | {r['size_mb']:.2f} | {r['build_seconds']:.1f}s | "
            f"**{r['map50']:.4f}** | {diff:+.4f} | **{r['map50_95']:.4f}** | {r['head_ap50']:.4f} | "
            f"{r['helmet_ap50']:.4f} | {r['cosine_similarity']} |"
        )
    print("=" * 118)

    report_md = out_dir / "rk3588_quant_benchmark_report.md"
    report_json = out_dir / "rk3588_quant_benchmark_results.json"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    # 自动挑出 INT8 中综合指标最高的优胜模型提示用户
    i8_candidates = [r for r in all_results if r["strategy"].startswith("i8_")]
    if i8_candidates:
        best_i8 = max(i8_candidates, key=lambda x: 0.1 * x["map50"] + 0.9 * x["map50_95"])
        print(
            f"\n[推荐上板模型] INT8 综合最优策略为 `{best_i8['strategy']}` "
            f"(mAP50={best_i8['map50']:.4f}, mAP50-95={best_i8['map50_95']:.4f}) -> {out_dir / best_i8['rknn_file']}"
        )
    print(f"[报告已保存] {report_md}")


if __name__ == "__main__":
    main()
