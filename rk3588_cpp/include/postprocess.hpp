#ifndef RK3588_HELMET_POSTPROCESS_HPP
#define RK3588_HELMET_POSTPROCESS_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "rknn_api.h"

namespace helmet {

// 严格对齐训练数据集 (Hard Hat Workers v5) 的 2 分类定义
constexpr int OBJ_CLASS_NUM = 2;
constexpr int DFL_REG_MAX = 16;

// 类别 ID 常量：0 = 未戴安全帽的裸头(告警), 1 = 已戴安全帽(合规)
constexpr int CLS_HEAD_NO_HELMET = 0;
constexpr int CLS_HELMET_SAFE = 1;

struct LetterboxInfo {
    int model_w = 640;
    int model_h = 640;
    int orig_w = 0;
    int orig_h = 0;
    float scale = 1.0f;
    int pad_left = 0;
    int pad_top = 0;
};

struct DetectionBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int class_id = 0;
    std::string class_name;
};

const char* get_class_name(int class_id);

/**
 * 9 分支 (box + cls + score_sum) × 3 尺度后处理：
 * - 当对应输出张量为 INT8 (want_float == 0) 时，直接在 int8 空间利用 score_sum 秒筛 99%+ 背景网格；
 * - 当对应输出张量为 FP32 (want_float == 1，如 FP16 模型或混合量化浮点分支) 时，自动走浮点分支解码；
 * - 最终执行分类别 NMS 并还原至原图像素坐标。
 */
void postprocess_9branch(
    const rknn_output* outputs,
    const std::vector<rknn_tensor_attr>& output_attrs,
    const LetterboxInfo& lb,
    float conf_thres,
    float nms_thres,
    std::vector<DetectionBox>& out_boxes,
    int max_det = 300
);

}  // namespace helmet

#endif  // RK3588_HELMET_POSTPROCESS_HPP
