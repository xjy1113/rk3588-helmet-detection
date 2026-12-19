# RK3588 安全帽佩戴检测与多模态复核系统

> 面向边缘侧算力盒的 **“小模型实时初筛 + 大模型异步复核”** 工业安全监控方案  
> 硬件平台：**RK3588（内置 NPU，运行 YOLOv8n INT8）+ 登临 KS20（32 GB 显存，运行 Qwen3.5-35B-A3B-GPTQ-Int4）**

本项目实现了从 **数据集微调、INT8 量化导出、RK3588 C++ NPU 部署、RTSP 实时拉流、多目标跟踪与三级去重、vLLM 多模态异步复核、离线 Web 看板** 到 **板端自动化评测框架** 的完整闭环。

---

## 核心实测指标

以下指标均在 **RK3588 + 登临 KS20 真机** 上实测（数据集：[Hard Hat Workers v5](https://universe.roboflow.com/joseph-nelson/hard-hat-workers/dataset/5)，划分 `test` 706 张 + `valid` 1,413 张 = **2,119 张**；完整明细见 [eval_out/eval_report.md](eval_out/eval_report.md)）。

### 1. 检测与复核精度

| 评测维度 | 指标 | test（706 张） | valid（1,413 张） | 合并（2,119 张） |
|---|---|---|---|---|
| **YOLO PC 端训练（FP32）** | mAP@0.5 / mAP@0.5:0.95 | — | **0.967 / 0.671** | — |
| **YOLO 板端 INT8（IoU≥0.5）** | 未戴帽 `head` P / R | **93.2% / 94.6%** | 90.5% / 94.2% | 91.5% / 94.4% |
| **YOLO 板端 INT8（IoU≥0.5）** | 已戴帽 `helmet` P / R | **95.7% / 94.5%** | 95.3% / 94.6% | 95.4% / 94.5% |
| **图片级报警（复核前）** | YOLO 报警准确率 | 92.0%（127/138） | 89.2%（240/269） | 90.2%（367/407） |
| **级联复核（YOLO + vLLM）** | 复核后报警准确率 | **93.7%** | **90.1%** | **91.3%** |
| **级联复核（YOLO + vLLM）** | 误报过滤率（误报降低比例） | **27.3%**（3/11） | **17.2%**（5/29） | **20.0%**（8/40） |
| **级联复核（YOLO + vLLM）** | 真违规保留率（基线 `max_tokens=36`） | **92.9%**（118/127） | **91.2%**（219/240） | **91.8%**（337/367） |
| **未戴帽人数计数** | 完全正确率 / MAE（YOLO vs vLLM） | 68.8% (0.47) vs 52.6% (0.92) | 60.6% (0.61) vs 44.7% (0.89) | 63.4% (0.56) vs 47.5% (0.90) |

> **评测口径说明**：仅将 YOLO 检出未戴帽（`head > 0`）的报警图送入 vLLM 复核，与线上级联逻辑一致；YOLO 漏报（2,119 张中共 29 张，test 13 / valid 16）无法被下游大模型补救，作为背景信息单独记录。`valid` 集曾用于训练挑选最佳轮次（epoch 46），正式结论以 `test` 集为准。

### 2. 端侧推理与系统性能

| 模块 | 运行平台 | 实测指标 |
|---|---|---|
| **YOLOv8n INT8 模型体积** | RK3588 NPU | **4.11 MB**（`helmet_rk3588_i8_normal.rknn`） |
| **纯 NPU 推理耗时** | RK3588 单核（Core 0） | 平均 **16.85 ms** / P95 **18.38 ms** |
| **单帧端到端耗时**（含前后处理） | RK3588 单核（Core 0） | 平均 **21.87 ms** / P95 **26.23 ms**（等效 **45.7 FPS**） |
| **实时视频流检测** | 大华 RTSP H.264 1080P | 满帧 **25 FPS** 稳定运行（NPU 单核 ~17 ms） |
| **vLLM 复核吞吐** | 登临 KS20（4 路并发） | **23.9 张/分钟**，407/407 请求 **0 失败** |
| **vLLM 单次复核时延** | 登临 KS20（4 路并发） | 平均 **9.19 s** / P50 **8.96 s** / P95 **12.03 s**（平均 222 输入 / 26 输出 tokens） |
| **vLLM 单请求稳态参考** | 登临 KS20（`concurrency=1`） | 约 **2.89 s**（TTFT **1.03 s**，解码 **11.8 tok/s**） |

---

## 系统架构

```text
大华 IP 摄像头 (RTSP H.264)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ RK3588 (C++17, 无外网第三方依赖)                           │
│  1. OpenCV 拉流 + Letterbox 预处理                        │
│  2. librknnrt NPU 单核 YOLOv8n INT8 推理 (~17ms/帧)       │
│  3. INT8 9 分支定点后处理 + NMS                            │
│  4. 多目标跟踪 + 三级去重 (帧确认 / ID 冷却 / 空间抑制)     │
│  5. 违规目标局部上下文裁剪 (max_side=640, 保留细节省 Token) │
└──────────────────────────┬───────────────────────────────┘
                           │ 非阻塞异步队列 (HTTP POST /v1/chat/completions)
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 登临 KS20 32GB (Docker + dl-vllm v0.16.0)                │
│  Qwen3.5-35B-A3B-GPTQ-Int4 (MoE 架构, 351 KV Blocks)     │
│  关闭 enable_thinking + 紧凑 JSON 输出                     │
└──────────────────────────┬───────────────────────────────┘
                           │ 确认违规 / 拦截误报回调 + 图文存盘
                           ▼
┌──────────────────────────────────────────────────────────┐
│ 内嵌 Web 可视化看板 (:8090, 纯离线内联 HTML/CSS/JS)        │
│  实时检测流 · 指标卡片 · 确认违规证据墙 · 原图/全景对比弹窗 │
└──────────────────────────────────────────────────────────┘
```

---

## 工程亮点与问题排查记录

1. **零新增依赖的板端 C++17 部署**
   - 针对目标工控盒离线环境（Debian 12 arm64、无外网 DNS），仅依赖系统自带 `OpenCV 4.6`、`librknnrt 2.3.2` 和 POSIX Socket 实现推理、HTTP 客户端、多线程并发评测与内嵌 Web 服务（前端零 CDN）。
2. **INT8 量化与 9 分支定点后处理**
   - 导出适合 RKNN NPU 的 9 分支解耦输出（`box + cls + score_sum × 3` 尺度），在 INT8 空间直接用 `score_sum` 预筛背景网格，单帧后处理耗时 < 1 ms。
3. **三级去重 + 非阻塞异步复核**
   - 通过 **连续帧确认（防瞬时抖动）+ Track ID 冷却 + 空间区域抑制** 过滤重复违规帧，避免压垮下游大模型队列；前端 25 FPS 视频流线程与后端 vLLM 复核线程完全解耦。
4. **国产算力卡（登临 KS20）vLLM 适配与 MoE 选型优化**
   - 从稠密模型 `Qwen3.5-27B-GPTQ-Int4`（解码仅 ~2.6 tok/s、仅 2 个 KV cache blocks）升级至 MoE 架构 `Qwen3.5-35B-A3B-GPTQ-Int4`（**351 KV blocks**、单图稳态解码 **11.8 tok/s**、端到端时延降至 **~2.9 s**）。
   - 定位并修复登临 `dl_gdn_attn.py` 在 `--enforce-eager` 下的 `non_spec_query_start_loc` 形状不匹配 Crash 与容器 Triton JIT 缺少 `llc` 环境问题。
5. **评测驱动的解析 Bug 发现与修复（Fail-Safe）**
   - 对 407 条大模型输出逐条排查后发现：**30 条（7.4%）缺少 `"u"` 字段**、**27 条（6.6%）触及 `max_tokens=36` 上限**、**17 条（4.2%）JSON 未闭合被截断**，导致原解析器在缺失 `"u"` 时默认判为合规，**误杀了 12 张真违规（占全部 30 张错杀的 40%）**。
   - **修复方案**（已合入 [vllm_verifier.cpp](rk3588_cpp/src/vllm_verifier.cpp)）：将 `max_tokens` 放宽至 `64`；JSON 未闭合或缺失 `"u"` 时改为 `parse_ok=false` 触发重试（绝不静默放行）；若 `p > h` 则直接判定存在违规。离线重算验证：仅此项安全兜底即可将真违规保留率从 **91.8% 提升至 95.1%（349/367）**，误报过滤率保持 **20.0%** 不变。

---

## 目录结构

```text
.
├── rk3588_cpp/
│   ├── include/            # 检测器、后处理、三级去重、vLLM 复核、Web 看板头文件
│   ├── src/
│   │   ├── helmet_detector.cpp
│   │   ├── postprocess.cpp
│   │   ├── violation_dedup.cpp
│   │   ├── vllm_verifier.cpp     # 支持异步回调 + 线程安全同步评测接口
│   │   ├── web_dashboard.cpp     # 内嵌 :8090 实时监控与违规证据墙
│   │   ├── main_image.cpp        # 单图 / 文件夹测速与推理
│   │   ├── main_camera.cpp       # RTSP 实时监控 + --view-only 独立看台模式
│   │   └── main_eval.cpp         # 板端数据集自动化评测（支持多线程并发与断点续跑）
│   ├── tools/eval_report.py      # 零依赖评测报告生成脚本（Python 标准库）
│   ├── CMakeLists.txt
│   └── build.sh
├── yolo_finetune/
│   ├── train.py / evaluate.py / export_rknn_onnx.py / rknn_convert_linux.py
│   ├── outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn   # 4.11 MB
│   └── runs/detect/helmet_yolov8n_50ep/weights/best.pt           # 6.18 MB
└── eval_out/
    ├── eval_report.md            # 完整板端实测报告
    ├── yolo_results.csv          # 2,119 张 YOLO 逐图检测明细
    ├── llm_results.csv           # 407 张 vLLM 复核逐条输出明细
    └── run_meta.txt              # 评测参数与耗时元数据
```

---

## 快速开始（RK3588 板端）

### 1. 编译

```bash
cd rk3588_cpp && bash build.sh
mkdir -p models && cp ../yolo_finetune/outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn models/
```

### 2. 启动实时监控 + Web 看板

```bash
./build/helmet_camera_demo ./models/helmet_rk3588_i8_normal.rknn --pass <摄像头密码>
# 仅启动网页查看历史确认违规记录（无需摄像头）：
./build/helmet_camera_demo --view-only
```

浏览器打开 `http://<盒子IP>:8090` 查看实时检测画面、统计指标及确认违规证据墙。

### 3. 复现板端离线评测

```bash
./build/helmet_eval ./models/helmet_rk3588_i8_normal.rknn <数据集根目录> --workers 4 --out ./eval_out
python3 tools/eval_report.py ./eval_out
```

---

## 已知局限与后续优化方向

1. **整图评测 vs 局部裁剪**：本次离线评测直接向大模型输入整图，在“8~14 人里仅 1 人未戴帽”的拥挤场景下，大模型容易漏数（18 张真实解析错杀中有 13 张属于 `gt_head == 1`）。下一步将评测改为与线上一致的 **局部上下文裁剪图**，预期可显著提升复核准确率。
2. **结构化输出稳定性**：基线评测中 7.4% 的回复出现非 JSON 前缀（如随机词、重复键名），计划测试 vLLM `response_format` / JSON Schema 约束或更简洁的英文 Prompt。
3. **数据集域差异**：`Hard Hat Workers` 以近景正面工地照为主，后续计划补充真实监控俯拍远景样本进行二次微调与域内评测。

---

## 相关文档

- [rk3588_cpp/README.md](rk3588_cpp/README.md) — 板端 C++ 模块说明
- [yolo_finetune/README.md](yolo_finetune/README.md) — 模型训练与 RKNN 量化说明
- [eval_out/eval_report.md](eval_out/eval_report.md) — 完整板端评测报告与错例清单
