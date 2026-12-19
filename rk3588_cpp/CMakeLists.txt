cmake_minimum_required(VERSION 3.16)
project(rk3588_helmet_detect LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

# 针对 RK3588 (Cortex-A76/A55 aarch64) 开启 O3 与本地 SIMD/NEON 向量化优化
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    add_compile_options(-O3 -Wall -mcpu=native -pthread)
else()
    add_compile_options(-O3 -Wall -pthread)
endif()

# 1. 查找板载 OpenCV (已确认板端预装 OpenCV 4.6.0)
find_package(OpenCV REQUIRED)
message(STATUS "Found OpenCV: ${OpenCV_VERSION}")

# 2. 查找板载 librknnrt.so (已确认板端预装 librknnrt 2.3.2)
find_library(RKNNRT_LIB
    NAMES rknnrt
    PATHS /usr/lib /usr/local/lib /usr/lib/aarch64-linux-gnu
    REQUIRED
)
message(STATUS "Found librknnrt: ${RKNNRT_LIB}")

# 3. 优先使用板端系统自带的 rknn_api.h，若板端未预装头文件则自动回退到工程内置的 v2.3.2 rknn_api.h
find_path(SYSTEM_RKNN_INCLUDE_DIR
    NAMES rknn_api.h
    PATHS /usr/include /usr/local/include /usr/include/rknn
)
if(SYSTEM_RKNN_INCLUDE_DIR)
    set(RKNN_INCLUDE_DIR ${SYSTEM_RKNN_INCLUDE_DIR})
    message(STATUS "Using system rknn_api.h: ${RKNN_INCLUDE_DIR}")
else()
    set(RKNN_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/rknpu2/include")
    message(STATUS "Using bundled rknn_api.h: ${RKNN_INCLUDE_DIR}")
endif()

# 4. 将核心检测器、多目标三级去重模块与异步 vLLM 复核客户端封装为静态库
add_library(helmet_detector_core STATIC
    src/postprocess.cpp
    src/helmet_detector.cpp
    src/violation_dedup.cpp
    src/vllm_verifier.cpp
    src/web_dashboard.cpp
)
target_include_directories(helmet_detector_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${RKNN_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(helmet_detector_core PUBLIC
    ${RKNNRT_LIB}
    ${OpenCV_LIBS}
    pthread
)

# 5. 阶段一可执行程序：单图 / 文件夹推理验证 + NPU 硬件测速
add_executable(helmet_image_demo src/main_image.cpp)
target_link_libraries(helmet_image_demo PRIVATE helmet_detector_core)

# 6. 阶段二可执行程序：大华 RTSP 摄像头实时拉流 + NPU YOLO 检测 + 网页实时预览
add_executable(helmet_camera_demo src/main_camera.cpp)
target_link_libraries(helmet_camera_demo PRIVATE helmet_detector_core)

# 7. 离线评测程序：数据集 YOLO(NPU) 检测 + vLLM 复核，对比误报过滤效果
add_executable(helmet_eval src/main_eval.cpp)
target_link_libraries(helmet_eval PRIVATE helmet_detector_core)
