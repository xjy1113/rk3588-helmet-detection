# RK3588 安全帽佩戴检测 C++ 板端部署工程

本工程面向 **RK3588 AI 盒子（Debian 12 `aarch64` / `g++ 12.2` / `OpenCV 4.6` / `librknnrt 2.3.2`）** 本地直编部署设计，支持 `helmet_rk3588_i8_normal.rknn`（以及 `i8_hybrid` / `fp16`）模型的单图验证、批量文件夹推理与 C++ 硬件基准测速。

## 1. 工程结构与解耦设计

```text
rk3588_cpp/
├── CMakeLists.txt                       # 自动链接板端 /usr/lib/librknnrt.so 与 OpenCV
├── build.sh                             # 板端一键编译脚本 (cmake + make -j8)
├── 3rdparty/rknpu2/include/rknn_api.h   # 内置 v2.3.x 兼容头文件（若板端无 /usr/include/rknn_api.h 自动启用）
├── include/
│   ├── helmet_detector.hpp              # 核心 SDK 类：detect(cv::Mat) -> 检测框 + 违规告警 + 分段耗时
│   └── postprocess.hpp                  # 2 分类常量 (0=head 未戴告警, 1=helmet 已戴合规) 与 9 分支解码声明
└── src/
    ├── helmet_detector.cpp              # Letterbox(114) + BGR转RGB + NPU 核心绑定 + 循环测速
    ├── postprocess.cpp                  # INT8 原生定点 score_sum 秒筛背景 + DFL Softmax + 分类别 NMS
    ├── main_image.cpp                   # 阶段一命令行入口（单图/文件夹验证 + --bench 纯硬件测速）
    └── main_camera.cpp                  # 阶段二命令行入口（大华 RTSP 实时拉流 + NPU YOLO 检测 + 8090 网页实时预览）
```

> **后期阶段二接入摄像头说明**：核心逻辑已全部封装在静态库 `helmet_detector_core` 的 `HelmetDetector::detect(const cv::Mat& frame)` 中，后期只需新建一个 `src/main_camera.cpp` 读取摄像头帧并直接传入 `detector.detect(frame)` 即可，算法与后处理代码零改动。

---

## 2. 上板编译与单图验证步骤（30 秒跑通）

### 第一步：在 WSL2（或 Windows 终端）将 C++ 工程、冠军模型与几张测试图传到 RK3588 盒子

将 `<user@box_ip>` 替换为您的 RK3588 SSH 登录地址（如 `linaro@192.168.x.x`）：

```bash
cd /mnt/c/Users/XJY/Desktop/helmet_detection

# 1. 在板端创建目录并上传 C++ 源码工程
ssh <user@box_ip> "mkdir -p ~/helmet_cpp/models ~/helmet_cpp/test_imgs"
scp -r rk3588_cpp/* <user@box_ip>:~/helmet_cpp/

# 2. 上传优胜模型 i8_normal（也可顺带把 fp16 一起传上去对比 C++ 真机速度！）
scp yolo_finetune/outputs/rknn_rk3588_models/helmet_rk3588_i8_normal.rknn <user@box_ip>:~/helmet_cpp/models/
scp yolo_finetune/outputs/rknn_rk3588_models/helmet_rk3588_fp16.rknn <user@box_ip>:~/helmet_cpp/models/

# 3. 随便挑 5 张独立测试集原图传上去做验证
scp $(ls image_data/test/images/*.png image_data/test/images/*.jpg 2>/dev/null | head -n 5) <user@box_ip>:~/helmet_cpp/test_imgs/
```

### 第二步：在 RK3588 AI 盒子的 SSH 终端一键本地编译

```bash
cd ~/helmet_cpp
bash build.sh
```
编译约 5 秒完成，生成 `./build/helmet_image_demo`。

### 第三步：运行单图/批量推理与 200 帧 NPU 硬件测速

```bash
cd ~/helmet_cpp

# 1. 测试单张图片（打印每个框的坐标置信度 + 保存画框告警图 result.jpg + 连续跑 200 帧测纯 NPU 与 C++ 后处理耗时）
./build/helmet_image_demo ./models/helmet_rk3588_i8_normal.rknn "$(ls ./test_imgs/* | head -n 1)" ./result.jpg --core 0 --bench 200

# 2. 对比测试 FP16 模型在真机上的单核延迟差异
./build/helmet_image_demo ./models/helmet_rk3588_fp16.rknn "$(ls ./test_imgs/* | head -n 1)" ./result_fp16.jpg --core 0 --bench 200

# 3. 批量测试整个 test_imgs 文件夹，结果图输出到 ./out_vis/
./build/helmet_image_demo ./models/helmet_rk3588_i8_normal.rknn ./test_imgs ./out_vis
```
