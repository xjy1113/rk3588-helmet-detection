#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
安全帽佩戴检测推理与实时违规告警脚本（支持单图 / 文件夹 / 视频 / 摄像头 / RTSP 流）

告警逻辑（对应数据集定义 0: head, 1: helmet）：
- 画面总人数 = helmet 数量 + head 数量
- 违规报警条件：只要 head（未戴安全帽的裸头）数量 > 0，立即标红框并触发顶部红色告警横幅！
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = PROJECT_DIR / "runs" / "detect" / "helmet_yolov8n" / "weights" / "best.pt"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".flv"}


def imread_unicode(img_path: Path):
    data = np.fromfile(str(img_path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(save_path: Path, img: np.ndarray):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    ext = save_path.suffix if save_path.suffix else ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(str(save_path))


def draw_detections_and_alarm(frame: np.ndarray, result, names: dict) -> tuple:
    """在单帧画面上绘制检测框与顶部安全状态横幅"""
    vis = frame.copy()
    head_count = 0
    helmet_count = 0

    if result.boxes is not None and len(result.boxes) > 0:
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls_id in zip(boxes_xyxy, confs, clss):
            cls_name = names.get(cls_id, str(cls_id))
            is_violation = (cls_name == "head" or cls_id == 0)
            if is_violation:
                head_count += 1
                color = (0, 0, 255)  # 红色：未戴安全帽
                tag = f"NO-HELMET {conf:.2f}"
            else:
                helmet_count += 1
                color = (0, 190, 0)  # 绿色：已戴安全帽
                tag = f"HELMET {conf:.2f}"

            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(vis, p1, p2, color, 2)
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty1 = max(0, p1[1] - th - 8)
            cv2.rectangle(vis, (p1[0], ty1), (p1[0] + tw + 6, ty1 + th + 6), color, -1)
            cv2.putText(
                vis,
                tag,
                (p1[0] + 3, ty1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

    total_workers = helmet_count + head_count
    is_alarm = head_count > 0
    banner_color = (0, 0, 210) if is_alarm else (0, 140, 0)
    status_str = "ALARM: NO HELMET!" if is_alarm else "STATUS: ALL SAFE"
    summary_text = f"{status_str} | Total: {total_workers} | Helmet: {helmet_count} | Unhatted(head): {head_count}"

    cv2.rectangle(vis, (0, 0), (vis.shape[1], 38), banner_color, -1)
    cv2.putText(vis, summary_text, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)

    return vis, total_workers, helmet_count, head_count


def run_on_images(model: YOLO, img_paths: list, out_dir: Path, imgsz: int, conf: float, iou: float, device: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    alarm_imgs = 0

    for img_path in img_paths:
        frame = imread_unicode(img_path)
        if frame is None:
            continue
        results = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
        vis, total, helmet_cnt, head_cnt = draw_detections_and_alarm(frame, results[0], model.names)
        if head_cnt > 0:
            alarm_imgs += 1
        save_path = out_dir / img_path.name
        imwrite_unicode(save_path, vis)
        flag = "[违规告警]" if head_cnt > 0 else "[合规]"
        print(f"  {flag} {img_path.name} -> 总人数: {total}, 已戴(helmet): {helmet_cnt}, 未戴(head): {head_cnt}")

    print(f"\n[推理完成] 共处理 {len(img_paths)} 张图片，其中触发未戴安全帽告警 {alarm_imgs} 张。结果保存在: {out_dir}")


def run_on_stream(model: YOLO, source: str, out_dir: Path, imgsz: int, conf: float, iou: float, device: str, show: bool):
    cap_src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    if not source.isdigit() and not source.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_video = out_dir / f"{Path(source).stem}_result.mp4"
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"[视频输出] 将保存至: {out_video}")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        results = model.predict(source=frame, imgsz=imgsz, conf=conf, iou=iou, device=device, verbose=False)
        vis, _, _, _ = draw_detections_and_alarm(frame, results[0], model.names)
        if writer is not None:
            writer.write(vis)
        if show:
            cv2.imshow("Helmet Detection (Press Q to quit)", vis)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    print(f"[完成] 共处理 {frame_idx} 帧。")


def main():
    parser = argparse.ArgumentParser(description="安全帽检测推理与违规告警脚本")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="模型权重 best.pt 路径")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="输入源：图片路径 / 图片文件夹 / 视频文件 / 摄像头编号 '0' / RTSP 地址",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    parser.add_argument("--conf", type=float, default=0.35, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--device", type=str, default="0", help="推理设备，如 '0' 或 'cpu'")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_DIR / "outputs" / "predictions"), help="结果保存目录")
    parser.add_argument("--show", action="store_true", help="视频/摄像头推理时实时弹窗显示画面")
    args = parser.parse_args()

    model = YOLO(args.weights)
    out_dir = Path(args.out_dir)
    src_path = Path(args.source)

    if src_path.is_dir():
        imgs = sorted([p for p in src_path.iterdir() if p.suffix.lower() in IMG_EXTS])
        run_on_images(model, imgs, out_dir, args.imgsz, args.conf, args.iou, args.device)
    elif src_path.is_file() and src_path.suffix.lower() in IMG_EXTS:
        run_on_images(model, [src_path], out_dir, args.imgsz, args.conf, args.iou, args.device)
    else:
        run_on_stream(model, args.source, out_dir, args.imgsz, args.conf, args.iou, args.device, args.show)


if __name__ == "__main__":
    main()
