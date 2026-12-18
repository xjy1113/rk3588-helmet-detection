#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

#include "helmet_detector.hpp"
#include "violation_dedup.hpp"
#include "vllm_verifier.hpp"
#include "web_dashboard.hpp"

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_running{true};

void signal_handler(int) {
    g_running.store(false);
}

rknn_core_mask parse_core_mask(const std::string& s) {
    if (s == "0") return RKNN_NPU_CORE_0;
    if (s == "1") return RKNN_NPU_CORE_1;
    if (s == "2") return RKNN_NPU_CORE_2;
    if (s == "01" || s == "2cores") return RKNN_NPU_CORE_0_1;
    if (s == "012" || s == "all" || s == "3cores") return RKNN_NPU_CORE_0_1_2;
    return RKNN_NPU_CORE_AUTO;
}

std::string make_timestamp_str() {
    std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&now, &tm_now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_now);
    return std::string(buf);
}

/**
 * 最新帧后台拉流器：
 * 独立线程持续读取 RTSP H.264 视频流，始终只保留最新一帧，零队列积压延迟，断流自动重连。
 */
class LatestFrameGrabber {
public:
    explicit LatestFrameGrabber(std::string source_url)
        : source_url_(std::move(source_url)) {}

    ~LatestFrameGrabber() {
        stop();
    }

    bool start() {
        setenv(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|stimeout;5000000",
            0
        );

        cv::VideoCapture cap;
        if (!open_capture(cap)) {
            std::cerr << "[错误] 无法打开视频流，请检查摄像头 IP、账号密码及 H.264 设置！\n";
            return false;
        }

        stream_w_ = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
        stream_h_ = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
        stream_fps_ = cap.get(cv::CAP_PROP_FPS);
        std::cout << "[RTSP] 视频流连接成功！分辨率: " << stream_w_ << "x" << stream_h_
                  << " | 标称帧率: " << (stream_fps_ > 0 ? stream_fps_ : 25.0) << " FPS\n";

        worker_ = std::thread(&LatestFrameGrabber::loop, this, std::move(cap));
        return true;
    }

    void stop() {
        if (!stopped_.exchange(true)) {
            cv_.notify_all();
            if (worker_.joinable()) {
                worker_.join();
            }
        }
    }

    bool wait_latest_frame(uint64_t& last_seq, cv::Mat& out_frame, int timeout_ms = 1000) {
        std::unique_lock<std::mutex> lk(mtx_);
        bool ok = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
            return stopped_.load() || !g_running.load() || seq_ > last_seq;
        });
        if (!ok || stopped_.load() || !g_running.load() || latest_frame_.empty()) {
            return false;
        }
        out_frame = latest_frame_.clone();
        last_seq = seq_;
        return true;
    }

    uint64_t grabbed_count() const { return total_grabbed_.load(); }

private:
    bool open_capture(cv::VideoCapture& cap) {
        bool is_index = !source_url_.empty() &&
                        std::all_of(source_url_.begin(), source_url_.end(), ::isdigit);
        if (is_index) {
            return cap.open(std::stoi(source_url_), cv::CAP_V4L2) ||
                   cap.open(std::stoi(source_url_));
        }
        if (cap.open(source_url_, cv::CAP_FFMPEG)) {
            cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
            return true;
        }
        return cap.open(source_url_);
    }

    void loop(cv::VideoCapture cap) {
        cv::Mat frame;
        int fail_streak = 0;

        while (g_running.load() && !stopped_.load()) {
            if (cap.read(frame) && !frame.empty()) {
                fail_streak = 0;
                total_grabbed_.fetch_add(1, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    latest_frame_ = frame;
                    ++seq_;
                }
                cv_.notify_one();
            } else {
                ++fail_streak;
                if (fail_streak >= 15) {
                    std::cerr << "[RTSP] 视频流中断，正在尝试重新连接摄像头...\n";
                    cap.release();
                    std::this_thread::sleep_for(std::chrono::seconds(2));
                    if (!g_running.load() || stopped_.load()) break;
                    if (open_capture(cap)) {
                        std::cout << "[RTSP] 视频流重新连接成功！\n";
                        fail_streak = 0;
                    }
                } else {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
        }
        cap.release();
    }

    std::string source_url_;
    std::thread worker_;
    std::mutex mtx_;
    std::condition_variable cv_;
    cv::Mat latest_frame_;
    uint64_t seq_ = 0;
    std::atomic<uint64_t> total_grabbed_{0};
    std::atomic<bool> stopped_{false};
    int stream_w_ = 0;
    int stream_h_ = 0;
    double stream_fps_ = 0.0;
};

void print_usage(const char* prog) {
    std::cout
        << "RK3588 大华监控实时安全帽检测与 Web 违规存证展示平台\n\n"
        << "用法 1 (实时监控 + 三级去重 + vLLM 复核 + 8090 网页展示平台):\n"
        << "  " << prog << " <model.rknn> --pass <摄像头密码> [选项]\n\n"
        << "用法 2 (仅启动 8090 确认违规记录展示网页，不连摄像头，随时汇报/查阅历史违规):\n"
        << "  " << prog << " --view-only [--alarm-dir ./confirmed_alarms] [--port 8090]\n\n"
        << "摄像头与 NPU 选项:\n"
        << "  --ip <str>             大华摄像头 IP (默认: 172.28.0.11)\n"
        << "  --user <str>           摄像头用户名 (默认: admin)\n"
        << "  --pass <str>           摄像头密码\n"
        << "  --stream <main|sub>    主码流 main(高清) 或辅码流 sub(低延迟) (默认: main)\n"
        << "  --conf <float>         YOLO 置信度阈值 (默认: 0.35)\n"
        << "  --nms  <float>         YOLO NMS IoU 阈值 (默认: 0.45)\n"
        << "  --core <str>           绑定 NPU 核心: 0 | 1 | 2 | auto | 012 (默认: 0)\n\n"
        << "三级去重与 vLLM 大模型复核选项:\n"
        << "  --confirm-frames <int> 同一目标连续多少帧未戴帽才触发大模型复核 (默认: 6 帧 ≈ 0.24s)\n"
        << "  --cooldown <float>     同一人员 TrackID 触发复核后的去重冷却秒数 (默认: 60.0 秒)\n"
        << "  --zone-cooldown <flt>  同一空间站位区域冷却秒数 (默认: 30.0 秒)\n"
        << "  --vllm-host <str>      vLLM 服务 IP (默认: 127.0.0.1)\n"
        << "  --vllm-port <int>      vLLM 服务端口 (默认: 8000)\n"
        << "  --vllm-model <str>     vLLM 服务模型名 (默认: qwen3.5)\n"
        << "  --alarm-dir <dir>      确认违规告警图与 JSON 保存及网页读取目录 (默认: ./confirmed_alarms)\n"
        << "  --no-vllm              仅开启 YOLO + 多目标去重抓拍，不调用 vLLM\n\n"
        << "Web 平台与显示选项:\n"
        << "  --port <int>           Web 平台端口 http://169.254.147.97:8090 (默认: 8090，传 0 关闭)\n"
        << "  --view-only            独立网页浏览模式：无需接摄像头，仅开启 Web 平台查阅已保存的确认违规记录\n"
        << "  --show                 在板端本地桌面弹出 OpenCV 窗口\n"
        << "  --max-frames <int>     运行指定帧数后自动退出 (默认: 0 持续运行，按 Ctrl+C 停止)\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGPIPE, SIG_IGN);

    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string model_path = "";
    std::string rtsp_url = "";
    std::string cam_ip = "172.28.0.11";
    std::string cam_user = "admin";
    std::string cam_pass = "";
    std::string stream_type = "main";

    float conf_thres = 0.35f;
    float nms_thres = 0.45f;
    std::string core_str = "0";
    int http_port = 8090;
    bool show_gui = false;
    bool view_only = false;
    int max_frames = 0;

    helmet::DedupConfig dedup_cfg;
    helmet::VllmVerifierConfig vllm_cfg;
    bool enable_vllm = true;

    int idx = 1;
    while (idx < argc) {
        std::string arg = argv[idx++];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--view-only") {
            view_only = true;
        } else if (arg == "--ip" && idx < argc) {
            cam_ip = argv[idx++];
        } else if (arg == "--user" && idx < argc) {
            cam_user = argv[idx++];
        } else if (arg == "--pass" && idx < argc) {
            cam_pass = argv[idx++];
        } else if (arg == "--stream" && idx < argc) {
            stream_type = argv[idx++];
        } else if (arg == "--conf" && idx < argc) {
            conf_thres = std::stof(argv[idx++]);
        } else if (arg == "--nms" && idx < argc) {
            nms_thres = std::stof(argv[idx++]);
        } else if (arg == "--core" && idx < argc) {
            core_str = argv[idx++];
        } else if (arg == "--confirm-frames" && idx < argc) {
            dedup_cfg.confirm_unhatted_frames = std::max(1, std::stoi(argv[idx++]));
        } else if (arg == "--cooldown" && idx < argc) {
            dedup_cfg.track_rearm_cooldown_sec = std::stod(argv[idx++]);
        } else if (arg == "--zone-cooldown" && idx < argc) {
            dedup_cfg.zone_cooldown_sec = std::stod(argv[idx++]);
        } else if (arg == "--vllm-host" && idx < argc) {
            vllm_cfg.host = argv[idx++];
        } else if (arg == "--vllm-port" && idx < argc) {
            vllm_cfg.port = std::stoi(argv[idx++]);
        } else if (arg == "--vllm-model" && idx < argc) {
            vllm_cfg.model_name = argv[idx++];
        } else if (arg == "--alarm-dir" && idx < argc) {
            vllm_cfg.save_dir = argv[idx++];
        } else if (arg == "--no-vllm") {
            enable_vllm = false;
        } else if (arg == "--port" && idx < argc) {
            http_port = std::stoi(argv[idx++]);
        } else if (arg == "--show") {
            show_gui = true;
        } else if (arg == "--max-frames" && idx < argc) {
            max_frames = std::stoi(argv[idx++]);
        } else if (arg.rfind("--", 0) != 0) {
            if (model_path.empty()) {
                model_path = arg;
            } else if (rtsp_url.empty()) {
                rtsp_url = arg;
            }
        } else {
            std::cerr << "[警告] 忽略未知参数: " << arg << "\n";
        }
    }

    // 独立网页查阅模式：无需摄像头和 NPU，直接启动 8090 Web 展示平台查看 confirmed_alarms
    if (view_only) {
        helmet::WebDashboardServer web_server(vllm_cfg.save_dir);
        helmet::DashboardTelemetry t;
        t.vllm_banner = "Standalone Evidence Viewer Mode (--view-only)";
        web_server.update_telemetry(t);
        if (!web_server.start(http_port, &g_running)) {
            return 1;
        }
        std::cout << "[独立查阅模式] 正在展示目录 " << vllm_cfg.save_dir
                  << " 下的确认违规记录 (按 Ctrl+C 停止)...\n";
        while (g_running.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
        web_server.stop();
        return 0;
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (rtsp_url.empty()) {
        if (cam_pass.empty()) {
            std::cerr << "[错误] 请提供完整 RTSP 地址，或使用 --pass <摄像头密码> 自动构建大华流地址！\n\n";
            print_usage(argv[0]);
            return 1;
        }
        int subtype = (stream_type == "sub" || stream_type == "1") ? 1 : 0;
        rtsp_url = "rtsp://" + cam_user + ":" + cam_pass + "@" + cam_ip +
                   ":554/cam/realmonitor?channel=1&subtype=" + std::to_string(subtype);
    }

    if (show_gui && std::getenv("DISPLAY") == nullptr) {
        std::cerr << "[提示] 当前是纯 SSH 终端（无 DISPLAY），已自动关闭本地弹窗，请使用 8090 Web 平台观看。\n";
        show_gui = false;
    }

    if (!enable_vllm && !vllm_cfg.save_dir.empty() && vllm_cfg.save_dir != "none") {
        fs::create_directories(vllm_cfg.save_dir);
    }

    // 1. 初始化 RK3588 NPU YOLO 检测器
    helmet::HelmetDetector detector;
    if (!detector.init(model_path, parse_core_mask(core_str))) {
        return 1;
    }

    // 2. 初始化三级去重跟踪器与 KS20 vLLM 异步复核引擎
    helmet::ViolationDeduplicator deduplicator(dedup_cfg);
    helmet::VllmAsyncVerifier verifier(vllm_cfg);
    if (enable_vllm) {
        verifier.start([&](int track_id, bool is_real_violation) {
            deduplicator.notify_vllm_result(track_id, is_real_violation);
        });
    }

    // 3. 启动 RTSP 最新帧拉流线程
    std::cout << "[RTSP] 正在连接大华摄像头视频流 (TCP 低延迟模式)...\n";
    LatestFrameGrabber grabber(rtsp_url);
    if (!grabber.start()) {
        return 1;
    }

    // 4. 启动 Web 监控与确认违规存证展示平台 (默认 8090 端口)
    helmet::WebDashboardServer web_server(vllm_cfg.save_dir);
    web_server.start(http_port, &g_running);

    std::cout << "=== 系统已就绪：NPU YOLO -> 多目标去重(防抖 "
              << dedup_cfg.confirm_unhatted_frames << " 帧 / ID冷却 "
              << dedup_cfg.track_rearm_cooldown_sec << "s) -> "
              << (enable_vllm ? ("vLLM(" + vllm_cfg.host + ":" + std::to_string(vllm_cfg.port) + ") 异步复核") : "仅本地抓拍(--no-vllm)")
              << " ===\n";

    uint64_t last_seq = 0;
    uint64_t processed_total = 0;
    uint64_t raw_yolo_alarm_frames = 0;

    uint64_t stat_frames = 0;
    double stat_npu_ms_sum = 0.0;
    double cur_fps_display = 25.0;
    double last_avg_npu_ms = 0.0;
    auto t_stat_start = Clock::now();
    bool first_frame_saved = false;

    cv::Mat frame;
    std::vector<helmet::TrackedObject> active_tracks;
    std::vector<helmet::VllmVerifyCandidate> new_candidates;

    while (g_running.load()) {
        if (!grabber.wait_latest_frame(last_seq, frame, 1000)) {
            continue;
        }

        // A. RK3588 NPU 实时推理
        helmet::FrameDetectionResult res = detector.detect(frame, conf_thres, nms_thres);
        ++processed_total;
        ++stat_frames;
        stat_npu_ms_sum += res.npu_infer_ms;
        if (last_avg_npu_ms <= 0.0) last_avg_npu_ms = res.npu_infer_ms;
        if (res.is_alarm) {
            ++raw_yolo_alarm_frames;
        }

        // B. 多目标跟踪与三级去重过滤
        deduplicator.update(frame, res, active_tracks, new_candidates);

        // C. 将通过三级去重的新事件异步投递给后台 vLLM 复核线程
        for (auto& cand : new_candidates) {
            if (enable_vllm) {
                std::cout << "  -> [去重触发送检] 捕获新疑似未戴帽人员 Track#" << cand.track_id
                          << " (连续 " << dedup_cfg.confirm_unhatted_frames
                          << " 帧确认，裁剪尺寸 " << cand.vllm_input_bgr.cols << "x" << cand.vllm_input_bgr.rows
                          << ")，已异步提交 KS20 vLLM 复核...\n";
                verifier.enqueue(std::move(cand));
            } else if (!vllm_cfg.save_dir.empty() && vllm_cfg.save_dir != "none") {
                char snap_path[160];
                std::snprintf(
                    snap_path,
                    sizeof(snap_path),
                    "%s/yolo_dedup_%s_id%d.jpg",
                    vllm_cfg.save_dir.c_str(),
                    make_timestamp_str().c_str(),
                    cand.track_id
                );
                cv::Mat vis_snap = helmet::ViolationDeduplicator::draw_tracked_scene(
                    cand.clean_full_bgr, res, active_tracks, cur_fps_display, "Mode: YOLO Dedup Only (--no-vllm)"
                );
                cv::imwrite(snap_path, vis_snap);
                std::cout << "  -> [YOLO去重抓拍] Track#" << cand.track_id << " 已保存: " << snap_path << "\n";
            }
        }

        // D. 按需渲染实时预览画面推送到 Web 平台
        std::string bottom_banner = enable_vllm ? verifier.latest_banner_text() : "vLLM Disabled (--no-vllm)";
        bool need_draw = show_gui || web_server.has_stream_clients() || !first_frame_saved;
        if (need_draw) {
            cv::Mat vis = helmet::ViolationDeduplicator::draw_tracked_scene(
                frame, res, active_tracks, cur_fps_display, bottom_banner
            );

            if (!first_frame_saved) {
                cv::imwrite("./camera_first_frame.jpg", vis);
                std::cout << "[提示] 首帧实时跟踪画面已保存至 ./camera_first_frame.jpg\n";
                first_frame_saved = true;
            }

            if (web_server.has_stream_clients()) {
                web_server.push_annotated_frame(vis);
            }

            if (show_gui) {
                cv::imshow("RK3588 NPU + KS20 vLLM Helmet System", vis);
                int key = cv::waitKey(1) & 0xFF;
                if (key == 27 || key == 'q') {
                    g_running.store(false);
                    break;
                }
            }
        }

        // E. 同步实时统计数据给 Web 仪表盘，并每秒在终端输出一行漏斗日志
        auto vst = verifier.stats();
        helmet::DashboardTelemetry tele;
        tele.fps = cur_fps_display;
        tele.npu_ms = last_avg_npu_ms;
        tele.cur_workers = res.total_workers;
        tele.cur_helmets = res.helmet_count;
        tele.cur_unhatted = res.head_no_helmet_count;
        tele.processed_frames = processed_total;
        tele.raw_yolo_alarms = raw_yolo_alarm_frames;
        tele.dedup_suppressed = deduplicator.total_dedup_suppressed();
        tele.vllm_submitted = vst.submitted;
        tele.vllm_confirmed = vst.confirmed_violations;
        tele.vllm_filtered = vst.filtered_false_alarms;
        tele.vllm_enabled = enable_vllm;
        tele.vllm_banner = bottom_banner;
        web_server.update_telemetry(tele);

        auto now = Clock::now();
        double elapsed_sec = std::chrono::duration<double>(now - t_stat_start).count();
        if (elapsed_sec >= 1.0) {
            cur_fps_display = static_cast<double>(stat_frames) / elapsed_sec;
            last_avg_npu_ms = stat_npu_ms_sum / static_cast<double>(stat_frames);

            std::printf(
                "[实时监控] FPS:%5.1f | NPU:%5.2fms | 画面(总:%d 戴:%d 未戴:%d) | 去重拦截:%4llu帧 | vLLM(送检:%llu 确认违规:%llu 拦误报:%llu)\n",
                cur_fps_display,
                last_avg_npu_ms,
                res.total_workers,
                res.helmet_count,
                res.head_no_helmet_count,
                static_cast<unsigned long long>(deduplicator.total_dedup_suppressed()),
                static_cast<unsigned long long>(vst.submitted),
                static_cast<unsigned long long>(vst.confirmed_violations),
                static_cast<unsigned long long>(vst.filtered_false_alarms)
            );
            std::fflush(stdout);

            stat_frames = 0;
            stat_npu_ms_sum = 0.0;
            t_stat_start = now;
        }

        if (max_frames > 0 && static_cast<int>(processed_total) >= max_frames) {
            std::cout << "[完成] 已达到指定测试帧数 (" << max_frames << " 帧)，正常退出。\n";
            break;
        }
    }

    web_server.stop();
    grabber.stop();
    verifier.stop();
    if (show_gui) {
        cv::destroyAllWindows();
    }

    auto vst = verifier.stats();
    std::cout << "\n================ 全链路运行统计漏斗 ================\n"
              << "  1. 摄像头累计拉流帧数     : " << grabber.grabbed_count() << " 帧\n"
              << "  2. RK3588 NPU 实时检测帧数: " << processed_total << " 帧\n"
              << "  3. YOLO 初筛检出未戴帽帧数: " << raw_yolo_alarm_frames << " 帧\n"
              << "  4. 三级去重拦截重复告警帧 : " << deduplicator.total_dedup_suppressed() << " 帧\n"
              << "  5. 去重后实际送检 vLLM 数 : " << vst.submitted << " 次\n"
              << "  6. vLLM 确认真实违规告警  : " << vst.confirmed_violations
              << " 次 (存证目录: " << vllm_cfg.save_dir << ")\n"
              << "  7. vLLM 识别拦截 YOLO 误报: " << vst.filtered_false_alarms << " 次\n"
              << "====================================================\n";
    return 0;
}
