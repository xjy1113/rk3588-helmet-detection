// 安全帽检测离线评测程序（RK3588 板端运行）
//
// 流程：
//   阶段 1：RK3588 NPU (.rknn INT8) 对数据集全部图片做 YOLO 检测，并与标注真值比对；
//   阶段 2：仅把 YOLO 判定"有人未戴安全帽"的图片送给本地 vLLM 复核（与线上级联逻辑一致）；
//   输出：yolo_results.csv / llm_results.csv / run_meta.txt，再由 tools/eval_report.py 生成报告。
//
// 说明：YOLO 判定"全员戴帽"但实际有人未戴（漏报）的图片不会送大模型，本评测不考核该类情况。

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "helmet_detector.hpp"
#include "vllm_verifier.hpp"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

struct GtBox {
    int cls = 0;
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
};

struct ImgRecord {
    std::string split;
    std::string name;
    std::string path;
    int width = 0;
    int height = 0;
    int gt_head = 0;
    int gt_helmet = 0;
    int yolo_head = 0;
    int yolo_helmet = 0;
    int head_tp = 0, head_fp = 0, head_fn = 0;
    int helmet_tp = 0, helmet_fp = 0, helmet_fn = 0;
    double pre_ms = 0, npu_ms = 0, post_ms = 0, total_ms = 0;
};

struct EvalArgs {
    std::string model_path;
    std::string data_root;
    std::vector<std::string> splits = {"test", "valid"};
    std::string out_dir = "./eval_out";
    int workers = 4;
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string model_name = "qwen3.5";
    float conf = 0.35f;
    float nms = 0.45f;
    std::string core = "0";
    int max_side = 640;
    int timeout_sec = 120;
    int limit = 0;
    bool yolo_only = false;
};

bool is_image_file(const fs::path& p) {
    if (!fs::is_regular_file(p)) return false;
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

rknn_core_mask parse_core_mask(const std::string& s) {
    if (s == "0") return RKNN_NPU_CORE_0;
    if (s == "1") return RKNN_NPU_CORE_1;
    if (s == "2") return RKNN_NPU_CORE_2;
    if (s == "012" || s == "all") return RKNN_NPU_CORE_0_1_2;
    return RKNN_NPU_CORE_AUTO;
}

std::vector<std::string> split_str(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

// CSV 字段转义：含逗号/引号/换行时用双引号包裹，内部引号加倍
std::string csv_field(const std::string& s) {
    bool need = s.find_first_of(",\"\r\n") != std::string::npos;
    if (!need) return s;
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else if (c == '\r' || c == '\n') out += ' ';
        else out += c;
    }
    out += "\"";
    return out;
}

// 读取 YOLO 格式标注：class cx cy w h（归一化坐标）
std::vector<GtBox> load_labels(const fs::path& label_path, int img_w, int img_h) {
    std::vector<GtBox> boxes;
    std::ifstream ifs(label_path);
    if (!ifs.is_open()) return boxes;
    std::string line;
    while (std::getline(ifs, line)) {
        std::istringstream ls(line);
        GtBox b;
        float cx, cy, w, h;
        if (!(ls >> b.cls >> cx >> cy >> w >> h)) continue;
        b.x1 = (cx - w / 2.0f) * img_w;
        b.y1 = (cy - h / 2.0f) * img_h;
        b.x2 = (cx + w / 2.0f) * img_w;
        b.y2 = (cy + h / 2.0f) * img_h;
        boxes.push_back(b);
    }
    return boxes;
}

float iou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {
    float ix1 = std::max(ax1, bx1), iy1 = std::max(ay1, by1);
    float ix2 = std::min(ax2, bx2), iy2 = std::min(ay2, by2);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float uni = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
    return uni > 0 ? inter / uni : 0.0f;
}

// 按类别贪心匹配（IoU >= 0.5），统计目标级 TP / FP / FN
void match_class(
    const std::vector<helmet::DetectionBox>& preds,
    const std::vector<GtBox>& gts,
    int cls,
    int& tp, int& fp, int& fn
) {
    std::vector<const helmet::DetectionBox*> p;
    for (const auto& d : preds) if (d.class_id == cls) p.push_back(&d);
    std::sort(p.begin(), p.end(), [](auto a, auto b) { return a->score > b->score; });

    std::vector<const GtBox*> g;
    for (const auto& b : gts) if (b.cls == cls) g.push_back(&b);
    std::vector<bool> used(g.size(), false);

    tp = fp = 0;
    for (const auto* d : p) {
        int best = -1;
        float best_iou = 0.5f;
        for (size_t i = 0; i < g.size(); ++i) {
            if (used[i]) continue;
            float v = iou(d->x1, d->y1, d->x2, d->y2, g[i]->x1, g[i]->y1, g[i]->x2, g[i]->y2);
            if (v >= best_iou) {
                best_iou = v;
                best = static_cast<int>(i);
            }
        }
        if (best >= 0) {
            used[best] = true;
            ++tp;
        } else {
            ++fp;
        }
    }
    fn = static_cast<int>(std::count(used.begin(), used.end(), false));
}

cv::Mat limit_max_side(const cv::Mat& img, int max_side) {
    if (max_side <= 0) return img;
    int m = std::max(img.cols, img.rows);
    if (m <= max_side) return img;
    double s = static_cast<double>(max_side) / m;
    cv::Mat out;
    cv::resize(img, out, cv::Size(static_cast<int>(img.cols * s), static_cast<int>(img.rows * s)), 0, 0, cv::INTER_AREA);
    return out;
}

void print_usage(const char* prog) {
    std::cout
        << "用法:\n"
        << "  " << prog << " <model.rknn> <数据集根目录> [选项]\n\n"
        << "数据集根目录下应包含 <split>/images 与 <split>/labels（YOLO 格式，0=head 未戴帽, 1=helmet）\n\n"
        << "选项:\n"
        << "  --splits <a,b>     评测的划分 (默认: test,valid)\n"
        << "  --out <dir>        结果输出目录 (默认: ./eval_out)\n"
        << "  --workers <int>    vLLM 并发请求数 (默认: 4；设为 1 可测得最干净的单请求时延)\n"
        << "  --host <ip>        vLLM 地址 (默认: 127.0.0.1)\n"
        << "  --port <int>       vLLM 端口 (默认: 8000)\n"
        << "  --model <name>     vLLM served-model-name (默认: qwen3.5)\n"
        << "  --conf <float>     YOLO 置信度阈值 (默认: 0.35，与线上一致)\n"
        << "  --nms <float>      NMS 阈值 (默认: 0.45)\n"
        << "  --core <str>       NPU 核心 0|1|2|auto|012 (默认: 0)\n"
        << "  --max-side <int>   送检图片最大边长 (默认: 640，与线上一致)\n"
        << "  --timeout <sec>    单次 vLLM 请求超时 (默认: 120)\n"
        << "  --limit <int>      每个划分最多评测多少张 (调试用，默认: 全部)\n"
        << "  --yolo-only        只跑 YOLO 阶段，不调用大模型\n\n"
        << "中断后重新运行同一命令即可断点续跑（已完成的大模型复核会自动跳过）。\n";
}

bool parse_args(int argc, char** argv, EvalArgs& a) {
    if (argc < 3) return false;
    a.model_path = argv[1];
    a.data_root = argv[2];
    for (int i = 3; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](void) -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (k == "--splits") a.splits = split_str(next(), ',');
        else if (k == "--out") a.out_dir = next();
        else if (k == "--workers") a.workers = std::max(1, std::stoi(next()));
        else if (k == "--host") a.host = next();
        else if (k == "--port") a.port = std::stoi(next());
        else if (k == "--model") a.model_name = next();
        else if (k == "--conf") a.conf = std::stof(next());
        else if (k == "--nms") a.nms = std::stof(next());
        else if (k == "--core") a.core = next();
        else if (k == "--max-side") a.max_side = std::stoi(next());
        else if (k == "--timeout") a.timeout_sec = std::stoi(next());
        else if (k == "--limit") a.limit = std::stoi(next());
        else if (k == "--yolo-only") a.yolo_only = true;
        else if (k == "-h" || k == "--help") return false;
        else std::cerr << "[警告] 未知参数已忽略: " << k << "\n";
    }
    return true;
}

// 读取已完成的大模型复核记录（split/image），用于断点续跑
std::set<std::string> load_done_keys(const fs::path& csv_path) {
    std::set<std::string> done;
    std::ifstream ifs(csv_path);
    if (!ifs.is_open()) return done;
    std::string line;
    std::getline(ifs, line);  // 表头
    while (std::getline(ifs, line)) {
        // 前 6 列不含逗号：split,image,gt_head,yolo_head,request_ok,parse_ok
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string c;
        for (int i = 0; i < 6 && std::getline(ss, c, ','); ++i) cols.push_back(c);
        if (cols.size() == 6 && cols[4] == "1" && cols[5] == "1") {
            done.insert(cols[0] + "/" + cols[1]);
        }
    }
    return done;
}

}  // namespace

int main(int argc, char** argv) {
    EvalArgs args;
    if (!parse_args(argc, argv, args)) {
        print_usage(argv[0]);
        return 1;
    }
    fs::create_directories(args.out_dir);

    // ---------------- 收集图片 ----------------
    std::vector<ImgRecord> records;
    for (const auto& sp : args.splits) {
        fs::path img_dir = fs::path(args.data_root) / sp / "images";
        if (!fs::is_directory(img_dir)) {
            std::cerr << "[错误] 找不到目录: " << img_dir << "\n";
            return 1;
        }
        std::vector<fs::path> files;
        for (const auto& e : fs::directory_iterator(img_dir)) {
            if (is_image_file(e.path())) files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        if (args.limit > 0 && static_cast<int>(files.size()) > args.limit) files.resize(args.limit);
        for (const auto& f : files) {
            ImgRecord r;
            r.split = sp;
            r.name = f.filename().string();
            r.path = f.string();
            records.push_back(r);
        }
        std::cout << "[数据] " << sp << ": " << files.size() << " 张\n";
    }
    if (records.empty()) {
        std::cerr << "[错误] 没有找到任何图片\n";
        return 1;
    }

    // ---------------- 阶段 1：YOLO (NPU) ----------------
    helmet::HelmetDetector detector;
    if (!detector.init(args.model_path, parse_core_mask(args.core))) return 1;

    std::cout << "\n=== 阶段 1/2：RK3588 NPU YOLO 检测 " << records.size() << " 张 (conf="
              << args.conf << ", nms=" << args.nms << ") ===\n";
    auto t_yolo0 = Clock::now();
    size_t yolo_alarm = 0;
    for (size_t i = 0; i < records.size(); ++i) {
        ImgRecord& r = records[i];
        cv::Mat bgr = cv::imread(r.path, cv::IMREAD_COLOR);
        if (bgr.empty()) {
            std::cerr << "  [跳过] 无法读取: " << r.path << "\n";
            continue;
        }
        r.width = bgr.cols;
        r.height = bgr.rows;

        fs::path label = fs::path(args.data_root) / r.split / "labels" / (fs::path(r.name).stem().string() + ".txt");
        std::vector<GtBox> gts = load_labels(label, r.width, r.height);
        for (const auto& g : gts) {
            if (g.cls == helmet::CLS_HEAD_NO_HELMET) ++r.gt_head;
            else if (g.cls == helmet::CLS_HELMET_SAFE) ++r.gt_helmet;
        }

        helmet::FrameDetectionResult res = detector.detect(bgr, args.conf, args.nms);
        r.yolo_head = res.head_no_helmet_count;
        r.yolo_helmet = res.helmet_count;
        r.pre_ms = res.preprocess_ms;
        r.npu_ms = res.npu_infer_ms;
        r.post_ms = res.postprocess_ms;
        r.total_ms = res.total_ms;
        match_class(res.boxes, gts, helmet::CLS_HEAD_NO_HELMET, r.head_tp, r.head_fp, r.head_fn);
        match_class(res.boxes, gts, helmet::CLS_HELMET_SAFE, r.helmet_tp, r.helmet_fp, r.helmet_fn);
        if (r.yolo_head > 0) ++yolo_alarm;

        if ((i + 1) % 200 == 0 || i + 1 == records.size()) {
            std::printf("  [YOLO] %zu/%zu  已报警 %zu 张\n", i + 1, records.size(), yolo_alarm);
        }
    }
    double yolo_wall = std::chrono::duration<double>(Clock::now() - t_yolo0).count();

    fs::path yolo_csv = fs::path(args.out_dir) / "yolo_results.csv";
    {
        std::ofstream ofs(yolo_csv);
        ofs << "split,image,width,height,gt_head,gt_helmet,yolo_head,yolo_helmet,"
               "head_tp,head_fp,head_fn,helmet_tp,helmet_fp,helmet_fn,"
               "pre_ms,npu_ms,post_ms,total_ms\n";
        for (const auto& r : records) {
            ofs << r.split << "," << csv_field(r.name) << "," << r.width << "," << r.height << ","
                << r.gt_head << "," << r.gt_helmet << "," << r.yolo_head << "," << r.yolo_helmet << ","
                << r.head_tp << "," << r.head_fp << "," << r.head_fn << ","
                << r.helmet_tp << "," << r.helmet_fp << "," << r.helmet_fn << ","
                << r.pre_ms << "," << r.npu_ms << "," << r.post_ms << "," << r.total_ms << "\n";
        }
    }
    std::printf("[YOLO 完成] 用时 %.1fs，YOLO 报警 %zu / %zu 张，结果: %s\n",
                yolo_wall, yolo_alarm, records.size(), yolo_csv.string().c_str());

    fs::path meta_path = fs::path(args.out_dir) / "run_meta.txt";
    auto write_meta = [&](double llm_wall, size_t llm_done_this_run) {
        std::ofstream m(meta_path);
        m << "model_rknn=" << args.model_path << "\n"
          << "splits=";
        for (size_t i = 0; i < args.splits.size(); ++i) m << (i ? "," : "") << args.splits[i];
        m << "\nconf=" << args.conf << "\nnms=" << args.nms << "\nnpu_core=" << args.core
          << "\nyolo_wall_sec=" << yolo_wall
          << "\nvllm_model=" << args.model_name
          << "\nvllm_workers=" << args.workers
          << "\nvllm_max_side=" << args.max_side
          << "\nllm_wall_sec=" << llm_wall
          << "\nllm_done_this_run=" << llm_done_this_run << "\n";
    };

    if (args.yolo_only) {
        write_meta(0.0, 0);
        std::cout << "[完成] 已按 --yolo-only 跳过大模型阶段\n";
        return 0;
    }

    // ---------------- 阶段 2：vLLM 复核（仅 YOLO 报警图） ----------------
    fs::path llm_csv = fs::path(args.out_dir) / "llm_results.csv";
    std::set<std::string> done = load_done_keys(llm_csv);

    std::vector<const ImgRecord*> todo;
    for (const auto& r : records) {
        if (r.yolo_head > 0 && r.width > 0 && !done.count(r.split + "/" + r.name)) todo.push_back(&r);
    }
    std::cout << "\n=== 阶段 2/2：vLLM 复核 YOLO 报警图 " << yolo_alarm << " 张（已完成 "
              << (yolo_alarm - std::min(yolo_alarm, todo.size())) << "，待处理 " << todo.size()
              << "，并发 " << args.workers << "）===\n";

    if (todo.empty()) {
        if (!fs::exists(meta_path)) write_meta(0.0, 0);  // 保留上次的吞吐统计
        std::cout << "[完成] 没有待复核的图片\n";
        return 0;
    }

    helmet::VllmVerifierConfig vcfg;
    vcfg.host = args.host;
    vcfg.port = args.port;
    vcfg.model_name = args.model_name;
    vcfg.save_dir = "none";
    vcfg.http_timeout_sec = args.timeout_sec;
    helmet::VllmAsyncVerifier verifier(vcfg);  // 仅使用同步接口，不启动后台线程

    if (!verifier.ping()) {
        std::cerr << "[错误] 无法连接 vLLM 服务 http://" << args.host << ":" << args.port
                  << "，请先确认容器已启动并就绪\n";
        return 1;
    }

    // 预热一次（排除首个请求的冷启动开销，不计入统计）
    {
        cv::Mat w = limit_max_side(cv::imread(todo.front()->path), args.max_side);
        auto wr = verifier.verify_sync(w);
        std::printf("[预热] 耗时 %.2fs（不计入统计）\n", wr.latency_sec);
    }

    bool new_file = !fs::exists(llm_csv);
    std::ofstream lofs(llm_csv, std::ios::app);
    if (new_file) {
        lofs << "split,image,gt_head,yolo_head,request_ok,parse_ok,llm_violation,"
                "llm_persons,llm_helmets,llm_unhatted,latency_sec,prompt_tokens,completion_tokens,"
                "raw_output,error\n";
        lofs.flush();
    }

    std::mutex out_mtx;
    std::atomic<size_t> next_idx{0};
    std::atomic<size_t> finished{0};
    auto t_llm0 = Clock::now();

    auto worker = [&]() {
        while (true) {
            size_t i = next_idx.fetch_add(1);
            if (i >= todo.size()) break;
            const ImgRecord& r = *todo[i];

            cv::Mat img = limit_max_side(cv::imread(r.path, cv::IMREAD_COLOR), args.max_side);
            helmet::VllmSyncResult res;
            for (int attempt = 0; attempt < 3; ++attempt) {
                res = verifier.verify_sync(img);
                if (res.request_ok && res.parse_ok) break;
                std::this_thread::sleep_for(std::chrono::seconds(2));
            }

            size_t n = finished.fetch_add(1) + 1;
            std::lock_guard<std::mutex> lk(out_mtx);
            lofs << r.split << "," << csv_field(r.name) << "," << r.gt_head << "," << r.yolo_head << ","
                 << (res.request_ok ? 1 : 0) << "," << (res.parse_ok ? 1 : 0) << ","
                 << (res.is_real_violation ? 1 : 0) << ","
                 << res.persons << "," << res.helmets << "," << res.unhatted << ","
                 << res.latency_sec << "," << res.prompt_tokens << "," << res.completion_tokens << ","
                 << csv_field(res.raw_content) << "," << csv_field(res.error) << "\n";
            lofs.flush();

            const char* truth = r.gt_head > 0 ? "真违规" : "误报";
            const char* verdict = !(res.request_ok && res.parse_ok) ? "失败"
                                  : (res.is_real_violation ? "确认违规" : "判为合规");
            std::printf("  [%zu/%zu] %-6s %-4s | 真值未戴=%d YOLO未戴=%d LLM未戴=%d -> %s | %.2fs\n",
                        n, todo.size(), r.split.c_str(), truth,
                        r.gt_head, r.yolo_head, res.unhatted, verdict, res.latency_sec);
        }
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < args.workers; ++i) pool.emplace_back(worker);
    for (auto& t : pool) t.join();

    double llm_wall = std::chrono::duration<double>(Clock::now() - t_llm0).count();
    write_meta(llm_wall, todo.size());
    std::printf("\n[vLLM 完成] 本次复核 %zu 张，用时 %.1fs，吞吐 %.1f 张/分钟\n",
                todo.size(), llm_wall, todo.size() * 60.0 / std::max(1e-6, llm_wall));
    std::cout << "下一步生成报告: python3 tools/eval_report.py " << args.out_dir << "\n";
    return 0;
}
