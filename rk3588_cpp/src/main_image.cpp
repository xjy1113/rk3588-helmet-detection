#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "helmet_detector.hpp"

namespace fs = std::filesystem;

namespace {

bool is_image_file(const fs::path& p) {
    if (!fs::is_regular_file(p)) return false;
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" || ext == ".webp");
}

rknn_core_mask parse_core_mask(const std::string& s) {
    if (s == "0") return RKNN_NPU_CORE_0;
    if (s == "1") return RKNN_NPU_CORE_1;
    if (s == "2") return RKNN_NPU_CORE_2;
    if (s == "01" || s == "2cores") return RKNN_NPU_CORE_0_1;
    if (s == "012" || s == "all" || s == "3cores") return RKNN_NPU_CORE_0_1_2;
    return RKNN_NPU_CORE_AUTO;
}

void print_usage(const char* prog) {
    std::cout
        << "用法:\n"
        << "  " << prog << " <model.rknn> <input_image_or_dir> [output_path] [选项]\n\n"
        << "选项:\n"
        << "  --conf <float>   置信度阈值 (默认: 0.35)\n"
        << "  --nms  <float>   NMS IoU 阈值 (默认: 0.45)\n"
        << "  --core <str>     绑定 NPU 核心: 0 | 1 | 2 | auto | 012 (默认: 0)\n"
        << "  --bench <int>    在首张输入图片上额外执行 N 次纯 NPU+C++后处理循环测速 (如 --bench 200)\n\n"
        << "示例:\n"
        << "  # 1. 单图测试并保存结果图 + 跑 200 帧 NPU 测速:\n"
        << "  " << prog << " helmet_rk3588_i8_normal.rknn test.jpg result.jpg --bench 200\n\n"
        << "  # 2. 批量测试整个文件夹:\n"
        << "  " << prog << " helmet_rk3588_i8_normal.rknn ./test_imgs ./results_dir\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage(argv[0]);
        return 1;
    }

    std::string model_path = argv[1];
    std::string input_path = argv[2];
    std::string output_path = "";

    float conf_thres = 0.35f;
    float nms_thres = 0.45f;
    std::string core_str = "0";
    int bench_loops = 0;

    int arg_idx = 3;
    if (arg_idx < argc && std::string(argv[arg_idx]).rfind("--", 0) != 0) {
        output_path = argv[arg_idx++];
    }

    while (arg_idx < argc) {
        std::string key = argv[arg_idx++];
        if (key == "--conf" && arg_idx < argc) {
            conf_thres = std::stof(argv[arg_idx++]);
        } else if (key == "--nms" && arg_idx < argc) {
            nms_thres = std::stof(argv[arg_idx++]);
        } else if (key == "--core" && arg_idx < argc) {
            core_str = argv[arg_idx++];
        } else if (key == "--bench" && arg_idx < argc) {
            bench_loops = std::stoi(argv[arg_idx++]);
        } else if (key == "-h" || key == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "[警告] 未知参数已忽略: " << key << "\n";
        }
    }

    helmet::HelmetDetector detector;
    if (!detector.init(model_path, parse_core_mask(core_str))) {
        return 1;
    }

    fs::path in_p(input_path);
    if (!fs::exists(in_p)) {
        std::cerr << "[错误] 输入路径不存在: " << input_path << "\n";
        return 1;
    }

    std::vector<fs::path> img_files;
    bool is_dir_mode = fs::is_directory(in_p);
    if (is_dir_mode) {
        for (const auto& entry : fs::directory_iterator(in_p)) {
            if (is_image_file(entry.path())) {
                img_files.push_back(entry.path());
            }
        }
        std::sort(img_files.begin(), img_files.end());
        if (output_path.empty()) output_path = "./cpp_results";
        fs::create_directories(output_path);
    } else {
        img_files.push_back(in_p);
        if (output_path.empty()) output_path = "./result.jpg";
    }

    if (img_files.empty()) {
        std::cerr << "[错误] 未找到可处理的图片文件: " << input_path << "\n";
        return 1;
    }

    std::cout << "\n=== 开始推理 (图片数: " << img_files.size()
              << ", conf=" << conf_thres << ", nms=" << nms_thres
              << ", NPU Core=" << core_str << ") ===\n";

    int alarm_img_count = 0;
    cv::Mat first_valid_img;

    for (const auto& img_p : img_files) {
        cv::Mat bgr = cv::imread(img_p.string(), cv::IMREAD_COLOR);
        if (bgr.empty()) {
            std::cerr << "  [跳过] 无法解码图片: " << img_p.string() << "\n";
            continue;
        }
        if (first_valid_img.empty()) {
            first_valid_img = bgr;
        }

        helmet::FrameDetectionResult res = detector.detect(bgr, conf_thres, nms_thres);
        if (res.is_alarm) alarm_img_count++;

        std::printf(
            "  %s %-28s | 总人数:%2d | 已戴(helmet):%2d | 未戴(head):%2d | 耗时: 预处理 %.2fms + NPU %.2fms + 后处理 %.3fms = %.2fms\n",
            res.is_alarm ? "[违规告警]" : "[全员合规]",
            img_p.filename().string().c_str(),
            res.total_workers,
            res.helmet_count,
            res.head_no_helmet_count,
            res.preprocess_ms,
            res.npu_infer_ms,
            res.postprocess_ms,
            res.total_ms
        );

        // 单图模式下同时打印每个检测框坐标与分数，方便与 PC Python/ONNX 逐框核对精度
        if (!is_dir_mode) {
            for (size_t i = 0; i < res.boxes.size(); ++i) {
                const auto& b = res.boxes[i];
                std::printf(
                    "    -> Box[%zu] cls=%d(%s) conf=%.4f xyxy=[%.1f, %.1f, %.1f, %.1f]\n",
                    i, b.class_id, b.class_name.c_str(), b.score, b.x1, b.y1, b.x2, b.y2
                );
            }
        }

        cv::Mat vis = helmet::HelmetDetector::draw_result(bgr, res);
        fs::path save_p = is_dir_mode ? (fs::path(output_path) / img_p.filename()) : fs::path(output_path);
        if (save_p.has_parent_path() && !save_p.parent_path().empty()) {
            fs::create_directories(save_p.parent_path());
        }
        cv::imwrite(save_p.string(), vis);
    }

    std::cout << "\n[完成] 共处理 " << img_files.size() << " 张图片，触发未戴安全帽告警 "
              << alarm_img_count << " 张。可视化结果已保存至: " << output_path << "\n";

    if (bench_loops > 0 && !first_valid_img.empty()) {
        detector.benchmark(first_valid_img, 20, bench_loops, conf_thres, nms_thres);
    }

    return 0;
}
