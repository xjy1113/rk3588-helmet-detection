# 安全帽佩戴检测 YOLO 微调与瑞芯微 RKNN 端侧部署工程

本目录存放面向 **`C:\Users\XJY\Desktop\helmet_detection\image_data`**（Hard Hat Workers `v5: raw_HeadHelmetClasses`）的完整微调、评估、告警推理及瑞芯微 Rockchip NPU 导出脚本。

## 1. 目录结构

```text
helmet_detection/
├── image_data/                      # 已下载的数据集 (7,035 张原尺寸图，70/20/10 划分)
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
└── yolo_finetune/                   # 本微调与部署代码目录
    ├── configs/
    │   └── helmet_data.yaml         # 修正绝对路径后的数据集配置 (0: head, 1: helmet)
    ├── check_dataset.py             # 步骤1：数据集检查 + 标注预览 + 生成 RKNN INT8 校准集
    ├── train.py                     # 步骤2：YOLO 微调训练主脚本（自动适配 GTX 1070 稳定性）
    ├── evaluate.py                  # 步骤3：test 独立测试集 mAP 评估脚本
    ├── predict.py                   # 步骤4：图片/视频/摄像头推理与未戴安全帽告警演示
    ├── export_rknn_onnx.py          # 步骤5：一键导出瑞芯微 NPU 专用 9 分支去 DFL 版 ONNX
    ├── rknn_convert_linux.py        # 步骤6：Linux / WSL2 下 rknn-toolkit2 INT8 量化转换脚本
    └── requirements.txt             # Python 依赖包说明
```

## 2. 类别与违规告警逻辑说明

数据集中包含 **2 个互斥类别**：
- **`0: head`** —— **未佩戴安全帽的裸露人头**（违规目标，可视化为红框）
- **`1: helmet`** —— **已佩戴安全帽的头部**（合规目标，可视化为绿框）

因此：
- **现场总人数** = `helmet 数量 + head 数量`
- **违规报警条件** = `head 数量 > 0`（检出几个 `head` 即有几人未戴安全帽）

---

## 3. 快速上手流程

### 第一步：校验数据集并生成 RKNN 量化校准集

```bash
cd C:\Users\XJY\Desktop\helmet_detection\yolo_finetune
python check_dataset.py
```
运行后会自动：
1. 核对 `train / valid / test` 的样本与类别分布；
2. 在 `outputs/dataset_preview/` 下生成 16 张带标注框的抽检图供肉眼确认；
3. 在 `outputs/rknn_calib/` 下抽取 150 张验证集图片并生成 `dataset.txt`（INT8 量化校准清单）与 `helmet_2_labels_list.txt`（板端标签文件）。

### 第二步：启动 YOLO 微调训练

```bash
# 默认使用端侧 NPU 最友好的纯卷积架构 yolov8n.pt，640x640 分辨率，100 轮
python train.py --model yolov8n.pt --epochs 100 --imgsz 640 --batch 16
```
> **提示**：
> - 若显存不足可将 `--batch 16` 调为 `--batch 8`；
> - 若中途中断，可执行 `python train.py --model runs/detect/helmet_yolov8n/weights/last.pt --resume` 断点续训；
> - 最优权重保存在 `runs/detect/helmet_yolov8n/weights/best.pt`。

### 第三步：在独立测试集上评估指标

```bash
python evaluate.py --weights runs/detect/helmet_yolov8n/weights/best.pt --split test
```

### 第四步：本地图片 / 视频 / 摄像头违规告警测试

```bash
# 测试整个 test 图片目录
python predict.py --weights runs/detect/helmet_yolov8n/weights/best.pt --source ../image_data/test/images

# 测试本地视频或 USB 摄像头 (0) 并实时弹窗显示
python predict.py --weights runs/detect/helmet_yolov8n/weights/best.pt --source 0 --show
```

### 第五步：导出瑞芯微 RKNN 专用 9 分支 ONNX

无需额外安装魔改版 Ultralytics，直接运行：

```bash
python export_rknn_onnx.py --weights runs/detect/helmet_yolov8n/weights/best.pt --imgsz 640
```
该脚本会自动剥离对 NPU INT8 量化不友好的 DFL 解码尾层，在 `outputs/rknn_calib/helmet_rknn_9branch.onnx` 生成与官方 `rknn_model_zoo` 完全对齐的 **9 输出节点静态 ONNX**（若同时需要普通 PC 端 ONNX，可附加 `--export-standard` 参数）。

### 第六步：在 Linux / WSL2 中量化为 `.rknn` 并上板

将 `outputs/rknn_calib/` 文件夹连同 `rknn_convert_linux.py` 复制到装有 `rknn-toolkit2` 的 Ubuntu / WSL2 环境执行（以 `rk3588` 为例，支持 `rk3576`、`rk3568`、`rv1106` 等）：

```bash
python rknn_convert_linux.py --onnx ./helmet_rknn_9branch.onnx --platform rk3588 --dtype i8 --dataset ./dataset.txt
```

在 `rknn_model_zoo/examples/yolov8` 板端工程中仅需修改两处即可交叉编译上板：
1. `cpp/postprocess.h`：将 `#define OBJ_CLASS_NUM 80` 改为 **`#define OBJ_CLASS_NUM 2`**；
2. 标签文件替换为 `helmet_2_labels_list.txt`（内容为 `head` 和 `helmet` 两行）。
