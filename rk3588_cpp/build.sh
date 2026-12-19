#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "=== 开始在 RK3588 本地编译安全帽检测 C++ 工程 ==="
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake -DCMAKE_BUILD_TYPE=Release ..
make -j"$(nproc)"

echo ""
echo "=== 编译成功！生成的可执行文件: ==="
echo "  1. 单图/批量测试 : ${BUILD_DIR}/helmet_image_demo"
echo "  2. 摄像头实时检测: ${BUILD_DIR}/helmet_camera_demo"
echo "  3. 数据集离线评测: ${BUILD_DIR}/helmet_eval"
echo ""
echo "大华监控实时运行示例:"
echo "  ${BUILD_DIR}/helmet_camera_demo ../models/helmet_rk3588_i8_normal.rknn --pass <你的摄像头密码>"
echo "  (启动后可在电脑浏览器打开 http://192.168.8.154:8090 实时观看带框监控画面)"
