#ifndef RK3588_HELMET_DETECTOR_HPP
#define RK3588_HELMET_DETECTOR_HPP

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "postprocess.hpp"
#include "rknn_api.h"

namespace helmet {

struct FrameDetectionResult {
    std::vector<DetectionBox> boxes;
    int helmet_count = 0;          // 已戴安全帽人数 (class_id == 1)
    int head_no_helmet_count = 0;  // 未戴安全帽人数 (class_id == 0)
    int total_workers = 0;         // 画面总人数 = helmet + head
    bool is_alarm = false;         // 违规报警标志: head_no_helmet_count > 0

    // 各阶段精细耗时统计 (毫秒)
    double preprocess_ms = 0.0;
    double npu_infer_ms = 0.0;
    double postprocess_ms = 0.0;
    double total_ms = 0.0;
};

class HelmetDetector {
public:
    HelmetDetector() = default;
    ~HelmetDetector();

    // 禁止隐式拷贝（rknn_context 需显式生命周期管理；多核并发时后续可扩展 dup_context）
    HelmetDetector(const HelmetDetector&) = delete;
    HelmetDetector& operator=(const HelmetDetector&) = delete;

    /**
     * 加载 .rknn 模型并绑定指定 RK3588 NPU 核心
     * @param model_path  .rknn 模型文件路径（如 helmet_rk3588_i8_normal.rknn）
     * @param core_mask   绑定核心：RKNN_NPU_CORE_0 / CORE_1 / CORE_2 / CORE_AUTO / CORE_0_1_2
     */
    bool init(const std::string& model_path, rknn_core_mask core_mask = RKNN_NPU_CORE_0);

    /**
     * 核心推理接口（单图测试与后期接入 USB/RTSP 摄像头视频帧均统一调用此函数）
     * @param bgr_img     OpenCV 默认读取的 BGR 图像帧
     * @param conf_thres  置信度阈值（默认 0.35）
     * @param nms_thres   NMS IoU 阈值（默认 0.45）
     */
    FrameDetectionResult detect(const cv::Mat& bgr_img, float conf_thres = 0.35f, float nms_thres = 0.45f);

    /**
     * 在原图副本上绘制检测框（未戴帽红框 / 已戴帽绿框）与顶部安全状态横幅
     */
    static cv::Mat draw_result(const cv::Mat& bgr_img, const FrameDetectionResult& res);

    /**
     * 纯 NPU 推理 + C++ INT8 定点后处理循环测速（排除磁盘读写干扰）
     */
    void benchmark(const cv::Mat& bgr_img, int warmup = 20, int loops = 200, float conf_thres = 0.35f, float nms_thres = 0.45f);

    int model_width() const { return model_w_; }
    int model_height() const { return model_h_; }

private:
    cv::Mat preprocess_letterbox_rgb(const cv::Mat& bgr_img, LetterboxInfo& lb_info) const;
    void release();

    rknn_context ctx_ = 0;
    bool initialized_ = false;
    std::vector<uint8_t> model_data_;

    rknn_input_output_num io_num_{};
    std::vector<rknn_tensor_attr> input_attrs_;
    std::vector<rknn_tensor_attr> output_attrs_;

    int model_w_ = 640;
    int model_h_ = 640;
    int model_c_ = 3;
};

}  // namespace helmet

#endif  // RK3588_HELMET_DETECTOR_HPP
