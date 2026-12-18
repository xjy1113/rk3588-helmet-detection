#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集完整性校验、标注框可视化抽检 & 瑞芯微 RKNN INT8 量化校准集生成脚本

功能：
1. 统计 train / valid / test 图像数量、标签数量及各类别 (0: head, 1: helmet) 实例框分布；
2. 检查是否存在越界坐标、空标签或损坏标签；
3. 随机抽取 16 张样本绘制真实标注框（head=红框, helmet=绿框）保存至 outputs/dataset_preview/；
4. 从 valid 验证集中均匀抽取 150 张图像，生成 outputs/rknn_calib/ 下的校准集图片、dataset.txt
   以及 rknn_model_zoo 所需的 helmet_2_labels_list.txt，方便后续拷贝到 Linux/WSL2 做 INT8 量化。
"""

import argparse
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR.parent / "image_data"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# BGR 颜色：0=head(红色告警), 1=helmet(绿色合规)
CLASS_NAMES = {0: "head", 1: "helmet"}
CLASS_COLORS = {0: (0, 0, 255), 1: (0, 200, 0)}


def imread_unicode(img_path: Path):
    """兼容 Windows 中文路径的图像读取"""
    data = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(save_path: Path, img: np.ndarray):
    """兼容 Windows 中文路径的图像保存"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    ext = save_path.suffix if save_path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(save_path))


def sync_data_yaml(data_dir: Path) -> Path:
    """同步更新 configs/helmet_data.yaml 中的数据集绝对路径"""
    yaml_path = PROJECT_DIR / "configs" / "helmet_data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": data_dir.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": {0: "head", 1: "helmet"},
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return yaml_path


def inspect_split(data_dir: Path, split_name: str):
    """检查单个数据集划分 (train / valid / test)"""
    img_dir = data_dir / split_name / "images"
    lbl_dir = data_dir / split_name / "labels"

    if not img_dir.exists():
        print(f"[警告] 未找到目录: {img_dir}")
        return [], Counter(), 0, 0

    images = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
    cls_counter = Counter()
    missing_labels = 0
    empty_labels = 0
    bad_boxes = 0

    for img_path in images:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels += 1
            continue

        content = lbl_path.read_text(encoding="utf-8").strip()
        if not content:
            empty_labels += 1
            continue

        for line in content.splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                bad_boxes += 1
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:])
            if cls_id not in CLASS_NAMES or not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                bad_boxes += 1
                continue
            cls_counter[cls_id] += 1

    total_boxes = sum(cls_counter.values())
    head_cnt = cls_counter[0]
    helmet_cnt = cls_counter[1]
    print(
        f"  [{split_name:<5}] 图片数: {len(images):>5} | 总框数: {total_boxes:>6} "
        f"| head(0,未戴): {head_cnt:>5} ({head_cnt / max(total_boxes, 1) * 100:4.1f}%) "
        f"| helmet(1,已戴): {helmet_cnt:>6} ({helmet_cnt / max(total_boxes, 1) * 100:4.1f}%) "
        f"| 空标签(背景图): {empty_labels} | 缺失/异常框: {missing_labels}/{bad_boxes}"
    )
    return images, cls_counter, missing_labels, bad_boxes


def save_preview_samples(data_dir: Path, train_images: list, num_samples: int = 16):
    """随机抽取样本绘制标注框，用于人工肉眼确认标签类别无误"""
    if not train_images:
        return
    preview_dir = PROJECT_DIR / "outputs" / "dataset_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    samples = random.sample(train_images, min(num_samples, len(train_images)))
    lbl_dir = data_dir / "train" / "labels"

    for idx, img_path in enumerate(samples, 1):
        img = imread_unicode(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").strip().splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                color = CLASS_COLORS.get(cls_id, (255, 255, 0))
                label_text = CLASS_NAMES.get(cls_id, str(cls_id))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img,
                    label_text,
                    (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
        save_path = preview_dir / f"sample_{idx:02d}_{img_path.stem}.jpg"
        imwrite_unicode(save_path, img)

    print(f"\n[完成] 已生成 {len(samples)} 张标注可视化预览图: {preview_dir}")


def build_rknn_calibration_set(valid_images: list, calib_count: int = 150, copy_images: bool = True):
    """生成瑞芯微 rknn-toolkit2 INT8 量化所需的校准图片目录与 dataset.txt"""
    if not valid_images:
        return

    calib_dir = PROJECT_DIR / "outputs" / "rknn_calib"
    calib_img_dir = calib_dir / "images"
    calib_dir.mkdir(parents=True, exist_ok=True)

    selected = random.sample(valid_images, min(calib_count, len(valid_images)))
    rel_lines = []

    for img_path in selected:
        if copy_images:
            calib_img_dir.mkdir(parents=True, exist_ok=True)
            dst = calib_img_dir / img_path.name
            shutil.copy2(img_path, dst)
            # 使用相对路径写入 dataset.txt，方便整个 rknn_calib 文件夹直接拷到 Linux / WSL2 使用
            rel_lines.append(f"./images/{img_path.name}")
        else:
            rel_lines.append(img_path.as_posix())

    dataset_txt = calib_dir / "dataset.txt"
    dataset_txt.write_text("\n".join(rel_lines) + "\n", encoding="utf-8")

    # 同步生成 rknn_model_zoo 板端推理所需的 2 分类标签文件
    labels_txt = calib_dir / "helmet_2_labels_list.txt"
    labels_txt.write_text("head\nhelmet\n", encoding="utf-8")

    print(f"[完成] 已准备 RKNN INT8 量化校准集 ({len(selected)} 张): {dataset_txt}")
    print(f"[完成] 已生成 rknn_model_zoo 板端标签文件: {labels_txt}")


def main():
    parser = argparse.ArgumentParser(description="安全帽数据集校验与 RKNN 校准集准备工具")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="image_data 数据集根目录")
    parser.add_argument("--calib-num", type=int, default=150, help="抽取的 RKNN INT8 量化校准集图片数量")
    parser.add_argument("--no-copy-calib", action="store_true", help="仅写入原图路径而不复制校准集图片")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    random.seed(args.seed)
    data_dir = Path(args.data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"未找到数据集目录: {data_dir}")

    yaml_path = sync_data_yaml(data_dir)
    print(f"=== 数据集根目录: {data_dir} ===")
    print(f"=== 已更新训练配置: {yaml_path} ===\n")

    train_imgs, _, _, _ = inspect_split(data_dir, "train")
    valid_imgs, _, _, _ = inspect_split(data_dir, "valid")
    inspect_split(data_dir, "test")

    save_preview_samples(data_dir, train_imgs, num_samples=16)
    build_rknn_calibration_set(valid_imgs, calib_count=args.calib_num, copy_images=not args.no_copy_calib)


if __name__ == "__main__":
    main()
