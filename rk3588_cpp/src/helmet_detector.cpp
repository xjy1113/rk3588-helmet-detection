#include "helmet_detector.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>

namespace helmet {

namespace {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(const Clock::time_point& start, const Clock::time_point& end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void dump_tensor_attr(const rknn_tensor_attr& attr) {
    std::printf(
        "  index=%u, name=%s, dims=[%u,%u,%u,%u], fmt=%d, type=%d, qnt=%d, zp=%d, scale=%.6f\n",
        attr.index,
        attr.name,
        attr.dims[0],
        attr.dims[1],
        attr.dims[2],
        attr.dims[3],
        static_cast<int>(attr.fmt),
        static_cast<int>(attr.type),
        static_cast<int>(attr.qnt_type),
        attr.zp,
        attr.scale
    );
}

}  // namespace

HelmetDetector::~HelmetDetector() {
    release();
}

void HelmetDetector::release() {
    if (ctx_ != 0) {
        rknn_destroy(ctx_);
        ctx_ = 0;
    }
    initialized_ = false;
}

bool HelmetDetector::init(const std::string& model_path, rknn_core_mask core_mask) {
    release();

    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::cerr << "[错误] 无法打开 RKNN 模型文件: " << model_path << "\n";
        return false;
    }
    std::streamsize file_size = ifs.tellg();
    if (file_size <= 0) {
        std::cerr << "[错误] RKNN 模型文件为空: " << model_path << "\n";
        return false;
    }
    model_data_.resize(static_cast<size_t>(file_size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(model_data_.data()), file_size)) {
        std::cerr << "[错误] 读取 RKNN 模型文件失败: " << model_path << "\n";
        return false;
    }

    int ret = rknn_init(&ctx_, model_data_.data(), static_cast<uint32_t>(model_data_.size()), 0, nullptr);
    if (ret < 0) {
        std::cerr << "[错误] rknn_init 失败，返回值: " << ret << "\n";
        return false;
    }

    // 绑定指定的 RK3588 NPU 核心
    ret = rknn_set_core_mask(ctx_, core_mask);
    if (ret < 0) {
        std::cerr << "[警告] rknn_set_core_mask 返回: " << ret << "，将使用系统默认调度。\n";
    }

    // 查询板载 SDK / 驱动版本
    rknn_sdk_version sdk_ver{};
    if (rknn_query(ctx_, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver)) == RKNN_SUCC) {
        std::cout << "[RKNN] Runtime API: " << sdk_ver.api_version << " | Driver: " << sdk_ver.drv_version << "\n";
    }

    // 查询输入/输出张量数量（预期 1 输入，9 输出分支）
    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret != RKNN_SUCC) {
        std::cerr << "[错误] 查询 RKNN 输入输出节点数失败: " << ret << "\n";
        release();
        return false;
    }
    if (io_num_.n_input != 1 || io_num_.n_output != 9) {
        std::cerr << "[错误] 预期模型为 1 输入 / 9 分支输出，当前模型为 "
                  << io_num_.n_input << " 输入 / " << io_num_.n_output << " 输出！\n";
        release();
        return false;
    }

    input_attrs_.resize(io_num_.n_input);
    for (uint32_t i = 0; i < io_num_.n_input; ++i) {
        std::memset(&input_attrs_[i], 0, sizeof(rknn_tensor_attr));
        input_attrs_[i].index = i;
        rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attrs_[i], sizeof(rknn_tensor_attr));
    }

    if (input_attrs_[0].fmt == RKNN_TENSOR_NCHW) {
        model_c_ = static_cast<int>(input_attrs_[0].dims[1]);
        model_h_ = static_cast<int>(input_attrs_[0].dims[2]);
        model_w_ = static_cast<int>(input_attrs_[0].dims[3]);
    } else {
        model_h_ = static_cast<int>(input_attrs_[0].dims[1]);
        model_w_ = static_cast<int>(input_attrs_[0].dims[2]);
        model_c_ = static_cast<int>(input_attrs_[0].dims[3]);
    }

    output_attrs_.resize(io_num_.n_output);
    std::cout << "[RKNN] 模型输入尺寸: " << model_w_ << "x" << model_h_ << "x" << model_c_ << " | 输出分支详情:\n";
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
        std::memset(&output_attrs_[i], 0, sizeof(rknn_tensor_attr));
        output_attrs_[i].index = i;
        rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
        dump_tensor_attr(output_attrs_[i]);
    }

    initialized_ = true;
    return true;
}

cv::Mat HelmetDetector::preprocess_letterbox_rgb(const cv::Mat& bgr_img, LetterboxInfo& lb) const {
    lb.model_w = model_w_;
    lb.model_h = model_h_;
    lb.orig_w = bgr_img.cols;
    lb.orig_h = bgr_img.rows;

    float r = std::min(
        static_cast<float>(model_h_) / static_cast<float>(lb.orig_h),
        static_cast<float>(model_w_) / static_cast<float>(lb.orig_w)
    );
    int new_w = static_cast<int>(std::round(static_cast<float>(lb.orig_w) * r));
    int new_h = static_cast<int>(std::round(static_cast<float>(lb.orig_h) * r));

    float dw = static_cast<float>(model_w_ - new_w) / 2.0f;
    float dh = static_cast<float>(model_h_ - new_h) / 2.0f;

    int top = static_cast<int>(std::round(dh - 0.1f));
    int bottom = static_cast<int>(std::round(dh + 0.1f));
    int left = static_cast<int>(std::round(dw - 0.1f));
    int right = static_cast<int>(std::round(dw + 0.1f));

    lb.scale = r;
    lb.pad_left = left;
    lb.pad_top = top;

    cv::Mat resized;
    if (lb.orig_w != new_w || lb.orig_h != new_h) {
        cv::resize(bgr_img, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = bgr_img;
    }

    cv::Mat padded_bgr;
    cv::copyMakeBorder(resized, padded_bgr, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    // 关键细节：OpenCV 默认是 BGR，必须转为 RGB uint8 连续内存块交给 NPU（模型内部已固化 std=255 归一化）
    cv::Mat padded_rgb;
    cv::cvtColor(padded_bgr, padded_rgb, cv::COLOR_BGR2RGB);
    if (!padded_rgb.isContinuous()) {
        padded_rgb = padded_rgb.clone();
    }
    return padded_rgb;
}

FrameDetectionResult HelmetDetector::detect(const cv::Mat& bgr_img, float conf_thres, float nms_thres) {
    FrameDetectionResult result;
    if (!initialized_ || bgr_img.empty()) {
        std::cerr << "[错误] 检测器未初始化或输入图像为空！\n";
        return result;
    }

    auto t0 = Clock::now();
    LetterboxInfo lb;
    cv::Mat rgb_640 = preprocess_letterbox_rgb(bgr_img, lb);
    auto t1 = Clock::now();

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.size = static_cast<uint32_t>(model_w_ * model_h_ * model_c_);
    input.fmt = RKNN_TENSOR_NHWC;
    input.pass_through = 0;
    input.buf = rgb_640.data;

    int ret = rknn_inputs_set(ctx_, 1, &input);
    if (ret != RKNN_SUCC) {
        std::cerr << "[错误] rknn_inputs_set 失败: " << ret << "\n";
        return result;
    }

    ret = rknn_run(ctx_, nullptr);
    if (ret != RKNN_SUCC) {
        std::cerr << "[错误] rknn_run 失败: " << ret << "\n";
        return result;
    }

    std::vector<rknn_output> outputs(io_num_.n_output);
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
        std::memset(&outputs[i], 0, sizeof(rknn_output));
        outputs[i].index = i;
        outputs[i].is_prealloc = 0;
        // 若该输出分支为 INT8 量化，则保持 want_float=0 直接取原始 int8 指针做极速阈值过滤！
        bool is_i8_branch = (output_attrs_[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
                             output_attrs_[i].type == RKNN_TENSOR_INT8);
        outputs[i].want_float = is_i8_branch ? 0 : 1;
    }

    ret = rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr);
    auto t2 = Clock::now();
    if (ret != RKNN_SUCC) {
        std::cerr << "[错误] rknn_outputs_get 失败: " << ret << "\n";
        return result;
    }

    postprocess_9branch(outputs.data(), output_attrs_, lb, conf_thres, nms_thres, result.boxes);
    rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
    auto t3 = Clock::now();

    for (const auto& b : result.boxes) {
        if (b.class_id == CLS_HEAD_NO_HELMET) {
            result.head_no_helmet_count++;
        } else if (b.class_id == CLS_HELMET_SAFE) {
            result.helmet_count++;
        }
    }
    result.total_workers = result.helmet_count + result.head_no_helmet_count;
    result.is_alarm = (result.head_no_helmet_count > 0);

    result.preprocess_ms = elapsed_ms(t0, t1);
    result.npu_infer_ms = elapsed_ms(t1, t2);
    result.postprocess_ms = elapsed_ms(t2, t3);
    result.total_ms = elapsed_ms(t0, t3);
    return result;
}

cv::Mat HelmetDetector::draw_result(const cv::Mat& bgr_img, const FrameDetectionResult& res) {
    cv::Mat vis = bgr_img.clone();

    for (const auto& b : res.boxes) {
        bool violation = (b.class_id == CLS_HEAD_NO_HELMET);
        cv::Scalar color = violation ? cv::Scalar(0, 0, 235) : cv::Scalar(0, 185, 0);
        char label_buf[64];
        std::snprintf(label_buf, sizeof(label_buf), "%s %.2f", violation ? "NO-HELMET" : "HELMET", b.score);

        cv::Point p1(static_cast<int>(b.x1), static_cast<int>(b.y1));
        cv::Point p2(static_cast<int>(b.x2), static_cast<int>(b.y2));
        cv::rectangle(vis, p1, p2, color, 2);

        int baseline = 0;
        cv::Size tsize = cv::getTextSize(label_buf, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &baseline);
        int ty1 = std::max(0, p1.y - tsize.height - 8);
        cv::rectangle(vis, cv::Point(p1.x, ty1), cv::Point(p1.x + tsize.width + 6, ty1 + tsize.height + 6), color, -1);
        cv::putText(
            vis,
            label_buf,
            cv::Point(p1.x + 3, ty1 + tsize.height + 2),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(255, 255, 255),
            2
        );
    }

    cv::Scalar banner_bg = res.is_alarm ? cv::Scalar(0, 0, 200) : cv::Scalar(0, 135, 0);
    char banner_text[160];
    std::snprintf(
        banner_text,
        sizeof(banner_text),
        "%s | Total: %d | Helmet: %d | Unhatted(head): %d | NPU: %.2fms",
        res.is_alarm ? "ALARM: NO HELMET!" : "STATUS: ALL SAFE",
        res.total_workers,
        res.helmet_count,
        res.head_no_helmet_count,
        res.npu_infer_ms
    );

    cv::rectangle(vis, cv::Point(0, 0), cv::Point(vis.cols, 38), banner_bg, -1);
    cv::putText(vis, banner_text, cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 255, 255), 2);
    return vis;
}

void HelmetDetector::benchmark(const cv::Mat& bgr_img, int warmup, int loops, float conf_thres, float nms_thres) {
    if (!initialized_ || bgr_img.empty() || loops <= 0) return;

    LetterboxInfo lb;
    cv::Mat rgb_640 = preprocess_letterbox_rgb(bgr_img, lb);

    rknn_input input{};
    input.index = 0;
    input.type = RKNN_TENSOR_UINT8;
    input.size = static_cast<uint32_t>(model_w_ * model_h_ * model_c_);
    input.fmt = RKNN_TENSOR_NHWC;
    input.pass_through = 0;
    input.buf = rgb_640.data;

    std::vector<rknn_output> outputs(io_num_.n_output);
    auto reset_outputs = [&]() {
        for (uint32_t i = 0; i < io_num_.n_output; ++i) {
            std::memset(&outputs[i], 0, sizeof(rknn_output));
            outputs[i].index = i;
            outputs[i].is_prealloc = 0;
            bool is_i8_branch = (output_attrs_[i].qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC &&
                                 output_attrs_[i].type == RKNN_TENSOR_INT8);
            outputs[i].want_float = is_i8_branch ? 0 : 1;
        }
    };

    std::vector<DetectionBox> boxes;
    for (int i = 0; i < warmup; ++i) {
        rknn_inputs_set(ctx_, 1, &input);
        rknn_run(ctx_, nullptr);
        reset_outputs();
        rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr);
        postprocess_9branch(outputs.data(), output_attrs_, lb, conf_thres, nms_thres, boxes);
        rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
    }

    std::vector<double> npu_times;
    std::vector<double> post_times;
    npu_times.reserve(loops);
    post_times.reserve(loops);

    auto t_all_start = Clock::now();
    for (int i = 0; i < loops; ++i) {
        auto t0 = Clock::now();
        rknn_inputs_set(ctx_, 1, &input);
        rknn_run(ctx_, nullptr);
        reset_outputs();
        rknn_outputs_get(ctx_, io_num_.n_output, outputs.data(), nullptr);
        auto t1 = Clock::now();

        postprocess_9branch(outputs.data(), output_attrs_, lb, conf_thres, nms_thres, boxes);
        rknn_outputs_release(ctx_, io_num_.n_output, outputs.data());
        auto t2 = Clock::now();

        npu_times.push_back(elapsed_ms(t0, t1));
        post_times.push_back(elapsed_ms(t1, t2));
    }
    double wall_ms = elapsed_ms(t_all_start, Clock::now());

    auto calc_stats = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        double mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
        double min_v = v.front();
        double p95 = v[static_cast<size_t>(static_cast<double>(v.size() - 1) * 0.95)];
        return std::tuple<double, double, double>{mean, min_v, p95};
    };

    auto [npu_mean, npu_min, npu_p95] = calc_stats(npu_times);
    auto [post_mean, post_min, post_p95] = calc_stats(post_times);
    double pure_npu_fps = 1000.0 / npu_mean;
    double npu_plus_post_fps = static_cast<double>(loops) * 1000.0 / wall_ms;

    std::printf("\n================ RK3588 C++ 真机基准测速 (%d 帧) ================\n", loops);
    std::printf("  纯 NPU 推理耗时  : 平均 %.2f ms | 最快 %.2f ms | P95 %.2f ms (折合单核 %.1f FPS)\n",
                npu_mean, npu_min, npu_p95, pure_npu_fps);
    std::printf("  C++ INT8 后处理  : 平均 %.3f ms | 最快 %.3f ms | P95 %.3f ms\n",
                post_mean, post_min, post_p95);
    std::printf("  NPU + 后处理吞吐 : %.1f FPS (平均每帧 %.2f ms)\n",
                npu_plus_post_fps, wall_ms / static_cast<double>(loops));
    std::printf("=================================================================\n");
}

}  // namespace helmet
