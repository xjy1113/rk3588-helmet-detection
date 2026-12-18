# RK3588 安全帽佩戴检测（YOLOv8 NPU 初筛 + vLLM 多模态复核）

基于 **RK3588 AI-BOX + 登临 KS20 算力卡** 的边缘端安全帽违规检测系统。

```
大华摄像头 (RTSP H.264)
   │
   ▼
RK3588 NPU  ── YOLOv8n INT8 实时检测 (25 FPS, ~17ms/帧)
   │
   ▼
多目标跟踪 + 三级去重 (避免同一人重复报警)
   │
   ▼
KS20 vLLM (Qwen3.5-35B-A3B-GPTQ-Int4) 异步复核，过滤误报
   │
   ▼
Web 看板 :8090  (实时画面 + 确认违规证据墙)
```

## 目录结构

| 目录 | 说明 |
|---|---|
| `rk3588_cpp/` | 板端 C++ 工程：NPU 推理、RTSP 拉流、去重、vLLM 复核、Web 看板 |
| `yolo_finetune/` | PC 端 YOLOv8 训练、评估、ONNX/RKNN 导出与量化脚本 |
| `yolo_finetune/outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn` | 最终部署的 INT8 模型 |
| `yolo_finetune/runs/detect/helmet_yolov8n_50ep/weights/best.pt` | 训练得到的 PyTorch 权重 |

## 板端快速开始

```bash
cd rk3588_cpp && bash build.sh
mkdir -p models && cp ../yolo_finetune/outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn models/
./build/helmet_camera_demo ./models/helmet_rk3588_i8_normal.rknn --pass <摄像头密码>
# 仅查看历史违规记录：
./build/helmet_camera_demo --view-only
```

浏览器打开 `http://<盒子IP>:8090`。

## 依赖

- 板端：Debian 12 arm64、g++ ≥ 12、OpenCV 4.x、librknnrt 2.3.x（无额外第三方库）
- 复核服务：OpenAI 兼容的 vLLM 接口 `http://127.0.0.1:8000/v1/chat/completions`

详见 [rk3588_cpp/README.md](rk3588_cpp/README.md) 与 [yolo_finetune/README.md](yolo_finetune/README.md)。
