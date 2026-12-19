# 基于 RK3588 异构算力的大小模型协同安全帽检测系统

面向边缘计算盒的 **“NPU 小模型实时初筛 + 算力卡多模态大模型异步复核”** 安全帽违规检测工程，覆盖从模型训练、INT8 量化导出、RK3588 C++17 推理部署、RTSP 摄像头实时拉流、多目标跟踪去重、vLLM 异步复核到离线 Web 可视化看板的完整链路。

- **主控与实时检测**：RK3588（内置 6 TOPS NPU，`librknnrt 2.3.2`，运行 `YOLOv8n INT8`）
- **多模态复核加速**：登临 KS20 算力卡（32 GB 显存，`dl-vllm v0.16.0`，运行 `Qwen3.5-35B-A3B-GPTQ-Int4`）
- **视频源与展示端**：大华 PoE 网络摄像头（RTSP H.264 1080P） + 板端内嵌 Web 看板（`:8090`）

---

## 一、完成了哪些工作

```text
大华 IP 摄像头 (RTSP H.264)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ RK3588 板端主程序 (C++17, OpenCV + librknnrt + POSIX)     │
│  • RTSP 实时拉流 + Letterbox 预处理                       │
│  • NPU 单核运行 YOLOv8n INT8 推理 + 9 分支定点后处理      │
│  • 多目标跟踪 + 三级去重（连续帧确认 / ID 冷却 / 区域抑制）│
│  • 违规目标局部上下文裁剪（限制最大边 640 px，节省 Token） │
└──────────────────────────┬───────────────────────────────┘
                           │ 非阻塞异步队列 (HTTP /v1/chat/completions)
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 登临 KS20 算力卡 (Docker + dl-vllm)                       │
│  • Qwen3.5-35B-A3B-GPTQ-Int4 多模态复核，过滤头盔反光/误检 │
└──────────────────────────┬───────────────────────────────┘
                           │ 确认真实违规图文落盘 / 误报豁免抑制
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 内嵌离线 Web 看板 (:8090)                                 │
│  • 实时监控画面 · 运行指标统计 · 确认违规证据墙与原图对比  │
└──────────────────────────────────────────────────────────┘
```

1. **YOLOv8n 微调与 RKNN INT8 量化导出**：在安全帽数据集上完成 50 轮微调，修改导出结构为适合 RK3588 NPU 的 **9 分支解耦输出**（3 尺度 `box + cls + score_sum`），量化为 **4.11 MB** INT8 `.rknn` 模型，并在 C++ 端实现基于 INT8 `score_sum` 阈值的快速网格预筛与定点后处理（单帧后处理 `< 1 ms`）。
2. **多目标跟踪去重与前后端异步解耦**：在 YOLO 与大模型之间设计 **连续帧确认 + Track ID 冷却 + 空间区域抑制** 三级去重状态机，将连续重复违规视频帧压缩为单次复核事件；通过有界异步队列解耦，保证前端 25 FPS 视频流零阻塞。
3. **登临 KS20 国产算力卡 vLLM 部署与提速**：完成驱动、SDK、`dlrt` 容器运行时及 `dl-vllm` 环境搭建，修复 `--enforce-eager` 下 GDN Attention 形状匹配与容器 Triton 编译环境问题；将复核模型由稠密 `27B-Int4`（2.56 tok/s）选型切换为 MoE 架构 `Qwen3.5-35B-A3B-GPTQ-Int4`，可用 KV Cache 扩容至 **351 Blocks**，单请求稳态解码速度提升至 **11.8 tok/s**。
4. **零外部依赖 C++17 板端工程与 Web 看板**：针对工控盒无外网环境，仅依赖板载 `OpenCV`、`librknnrt` 与 Linux 原生 Socket 实现推理、HTTP 客户端、多线程板端评测工具及纯内联离线 Web 看板。

---

## 二、量化策略对比与模型选型（WSL2 仿真）

面向 RK3588 部署，最终选用 **INT8 Normal**。与 ONNX FP32 基准相比，模型文件从 12.02 MB 缩小到 **4.11 MB**，体积减少 **65.8%**。在本次评测中，该方案的 mAP50 和未戴帽目标 AP50 均最高。

| 模型与量化策略 | 文件大小 | mAP50 | mAP50–95 | 未戴帽 AP50 |
|:---|---:|---:|---:|---:|
| ONNX FP32 | 12.02 MB | 96.62% | 68.91% | 95.43% |
| RKNN FP16 | 7.22 MB | 96.62% | 68.91% | 95.42% |
| **INT8 Normal** | **4.11 MB** | **96.76%** | **69.17%** | **95.84%** |
| INT8 KL | 4.11 MB | 96.46% | 68.66% | 95.43% |
| INT8 Hybrid | 4.14 MB | 96.57% | 68.73% | 95.69% |
| INT8 MMSE | 4.11 MB | 96.57% | 68.94% | 95.28% |

[量化评测脚本](yolo_finetune/rknn_benchmark_rk3588.py) 在 WSL2 中使用同一批 706 张图片、640 × 640 输入和相同的后处理流程。FP32 基准由 ONNX Runtime 在 CPU 上运行，RKNN 模型由 RKNN-Toolkit2 仿真运行。

> MMSE 使用 50 张校准图片，其他三种 INT8 方案各使用 150 张。表中结果反映各自配置下的表现。

---

## 三、真机实测效果与指标

系统在 **RK3588 + 登临 KS20** 上实测，逐图检测和复核记录见 [`eval_out/`](eval_out/)。

### 1. 端侧推理与系统性能

| 测试项 | 硬件与配置 | 实测结果 |
|---|---|---|
| **部署模型体积** | `helmet_rk3588_i8_normal.rknn`（INT8） | **4.11 MB** |
| **YOLO 纯 NPU 推理耗时** | RK3588 单核（Core 0，640×640） | 平均 **16.85 ms**（P95 **18.38 ms**） |
| **YOLO 单帧总耗时**（含前后处理） | RK3588 单核（Core 0） | 平均 **21.87 ms**，等效 **45.7 FPS** |
| **摄像头实时视频流压测** | 大华 RTSP H.264 实测拉流 | 满帧 **25.0 FPS** 稳定运行（连续 892 帧检测、61 帧未戴帽压缩为 1 次抓拍） |
| **大模型单次复核速度**（单请求稳态） | 登临 KS20，`Qwen3.5-35B-A3B-GPTQ-Int4` | 端到端 **2.89 s**（首字 TTFT **1.03 s**，生成 **11.82 tok/s**，单请求 KV 占用 **1.14%**） |
| **大模型批量复核吞吐**（4 路并发） | 登临 KS20，407 张报警图连续压测 | **23.9 张/分钟**，单次平均 **9.19 s**，**407 / 407 请求零失败** |

### 2. 大模型复核使图片级误报率相对降低 20%

在 2,119 张评测图片中，1,723 张标注为合规。YOLO 对其中 40 张发出误报，大模型复核后将误报减少到 32 张。

| 指标 | 仅 YOLO | YOLO + 大模型协同 |
|:---|---:|---:|
| **图片级误报率（FPR）** | **2.32%**（40 / 1,723） | **1.86%**（32 / 1,723） |

误报率按误报图片数占全部合规图片数的比例计算。查看[复核明细与错例](eval_out/eval_report.md)。

### 3. YOLO 训练与目标检测精度

YOLOv8n 的 FP32 模型训练后达到 mAP@0.5 **0.967**、mAP@0.5:0.95 **0.671**。板端 INT8 模型在 IoU ≥ 0.5 时，未戴帽目标（`head`）的精确率为 **91.46%**，召回率为 **94.38%**。已戴帽目标（`helmet`）的精确率为 **95.43%**，召回率为 **94.54%**。

<p align="center">
  <img src="yolo_finetune/runs/detect/helmet_yolov8n_50ep/results.svg" width="92%" alt="YOLOv8n 50 Epochs Training Curves" />
</p>

<p align="center">
  <img src="yolo_finetune/runs/val/eval_test/val_batch0_pred.jpg" width="72%" alt="安全帽检测示例" />
</p>

---

## 四、工程目录

```text
.
├── rk3588_cpp/                  # RK3588 板端 C++17 部署工程
│   ├── include/                 # 检测器、9 分支后处理、三级去重、vLLM 复核、Web 看板头文件
│   ├── src/
│   │   ├── helmet_detector.cpp  # librknnrt 模型加载、Letterbox 预处理与 NPU 推理
│   │   ├── postprocess.cpp      # INT8 9 分支定点快速解码与 NMS
│   │   ├── violation_dedup.cpp  # 多目标跟踪与三级去重状态机 + 局部上下文裁剪
│   │   ├── vllm_verifier.cpp    # vLLM OpenAI 兼容多模态异步/同步复核客户端
│   │   ├── web_dashboard.cpp    # 内嵌 :8090 实时监控流与确认违规证据看板
│   │   ├── main_image.cpp       # 单图 / 文件夹推理与 NPU 纯算力测速
│   │   ├── main_camera.cpp      # RTSP 实时监控主程序（支持 --view-only 独立看台）
│   │   └── main_eval.cpp        # 板端数据集批量评测程序（支持多线程并发与断点续跑）
│   ├── tools/eval_report.py     # 评测指标汇总脚本（仅依赖 Python 标准库）
│   ├── CMakeLists.txt
│   └── build.sh
├── yolo_finetune/               # PC 端 YOLOv8 训练、评估、9 分支 ONNX 导出与 RKNN 量化脚本
│   ├── outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn
│   └── runs/                    # 50 轮训练权重 best.pt、曲线与检测示例
└── eval_out/                    # 板端真机实测结果（报告 + 2,119 张 YOLO 明细 + 407 条 vLLM 明细）
```

---

## 五、板端编译与运行

```bash
# 1. 在 RK3588 上编译
cd rk3588_cpp && bash build.sh
mkdir -p models && cp ../yolo_finetune/outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn models/

# 2. 启动 RTSP 实时检测 + vLLM 异步复核 + Web 看板 (:8090)
./build/helmet_camera_demo ./models/helmet_rk3588_i8_normal.rknn --pass <摄像头密码>

# 3. 仅启动 Web 看板查阅已确认的违规存证（无需连接摄像头）
./build/helmet_camera_demo --view-only

# 4. 运行板端数据集批量评测并生成报告
./build/helmet_eval ./models/helmet_rk3588_i8_normal.rknn <数据集目录> --workers 4 --out ./eval_out
python3 tools/eval_report.py ./eval_out
```
