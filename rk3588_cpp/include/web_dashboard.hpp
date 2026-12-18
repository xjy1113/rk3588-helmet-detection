#ifndef RK3588_WEB_DASHBOARD_HPP
#define RK3588_WEB_DASHBOARD_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/opencv.hpp>

namespace helmet {

struct DashboardTelemetry {
    double fps = 0.0;
    double npu_ms = 0.0;
    int cur_workers = 0;
    int cur_helmets = 0;
    int cur_unhatted = 0;
    uint64_t processed_frames = 0;
    uint64_t raw_yolo_alarms = 0;
    uint64_t dedup_suppressed = 0;
    uint64_t vllm_submitted = 0;
    uint64_t vllm_confirmed = 0;
    uint64_t vllm_filtered = 0;
    bool vllm_enabled = true;
    std::string vllm_banner;
};

/**
 * 内置零依赖 Web 监控与违规存证展示平台 (默认端口 8090)：
 * - GET /                   : 响应式暗色安防监控与“vLLM确认违规证据库”单页应用（100% 离线可用，无外网 CDN 依赖）
 * - GET /stream             : MJPEG 实时带框监控视频流
 * - GET /api/status         : 实时遥测与漏斗统计 JSON
 * - GET /api/alarms         : 读取 confirmed_alarms 目录下的所有已确认违规 JSON 记录列表（按时间倒序）
 * - GET /evidence/<file>    : 安全读取 confirmed_alarms 目录下的现场全景存证图与送检裁剪原图
 */
class WebDashboardServer {
public:
    explicit WebDashboardServer(std::string evidence_dir = "./confirmed_alarms");
    ~WebDashboardServer();

    bool start(int port, std::atomic<bool>* external_running_flag);
    void stop();

    bool has_stream_clients() const {
        return stream_clients_.load(std::memory_order_relaxed) > 0;
    }

    void push_annotated_frame(const cv::Mat& vis_bgr);
    void update_telemetry(const DashboardTelemetry& t);

private:
    static bool send_all(int fd, const void* data, size_t len);
    static void send_http_response(
        int fd,
        const char* status,
        const char* content_type,
        const void* body,
        size_t body_len,
        const char* extra_headers = ""
    );

    void accept_loop();
    void handle_client(int cfd);
    void serve_index_html(int cfd);
    void serve_mjpeg_stream(int cfd);
    void serve_api_status(int cfd);
    void serve_api_alarms(int cfd);
    void serve_evidence_file(int cfd, const std::string& filename);

    bool is_running() const {
        return !stopped_.load(std::memory_order_relaxed) &&
               (ext_running_ == nullptr || ext_running_->load(std::memory_order_relaxed));
    }

    std::string evidence_dir_;
    int listen_fd_ = -1;
    int port_ = 8090;
    std::atomic<bool>* ext_running_ = nullptr;
    std::atomic<bool> stopped_{false};
    std::thread accept_thread_;

    // MJPEG 视频流帧缓存
    std::mutex jpg_mtx_;
    std::condition_variable jpg_cv_;
    std::vector<uchar> latest_jpeg_;
    uint64_t jpg_seq_ = 0;
    std::atomic<int> stream_clients_{0};

    // 实时遥测状态缓存
    mutable std::mutex tele_mtx_;
    DashboardTelemetry telemetry_{};
};

}  // namespace helmet

#endif  // RK3588_WEB_DASHBOARD_HPP
