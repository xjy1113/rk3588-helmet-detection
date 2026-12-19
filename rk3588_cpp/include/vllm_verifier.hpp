#ifndef RK3588_VLLM_VERIFIER_HPP
#define RK3588_VLLM_VERIFIER_HPP

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

#include <opencv2/opencv.hpp>

#include "violation_dedup.hpp"

namespace helmet {

struct VllmVerifierConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string model_name = "qwen3.5";
    std::string save_dir = "./confirmed_alarms";
    size_t max_queue_size = 4;     // 有界异步队列，防止突发海量目标积压内存
    int http_timeout_sec = 45;     // 单次请求超时秒数
    int jpeg_quality = 85;
};

struct VllmVerifyStats {
    uint64_t submitted = 0;
    uint64_t queue_dropped = 0;
    uint64_t completed = 0;
    uint64_t confirmed_violations = 0;
    uint64_t filtered_false_alarms = 0;
    uint64_t failed_requests = 0;
};

// 同步复核结果（离线评测程序使用，与线上异步复核共用同一提示词与解析逻辑）
struct VllmSyncResult {
    bool request_ok = false;        // HTTP 请求是否成功
    bool parse_ok = false;          // 模型输出是否解析成功
    bool is_real_violation = false; // 大模型判定为真实违规
    int persons = -1;
    int helmets = -1;
    int unhatted = -1;
    int prompt_tokens = -1;
    int completion_tokens = -1;
    double latency_sec = 0.0;
    std::string raw_content;
    std::string error;
};

class VllmAsyncVerifier {
public:
    using ResultCallback = std::function<void(int track_id, bool is_real_violation)>;

    explicit VllmAsyncVerifier(const VllmVerifierConfig& cfg = VllmVerifierConfig{});
    ~VllmAsyncVerifier();

    bool start(ResultCallback cb = nullptr);
    void stop();

    /**
     * 非阻塞入队：前端 25FPS 检测线程调用此函数耗时 < 0.05ms
     */
    bool enqueue(VllmVerifyCandidate&& cand);

    std::string latest_banner_text() const;
    VllmVerifyStats stats() const;

    /**
     * 同步阻塞复核单张图（线程安全，可多线程并发调用；不写证据文件、不更新统计计数）
     */
    VllmSyncResult verify_sync(const cv::Mat& bgr) const;

    /** 检查 vLLM 服务是否在线 */
    bool ping() const;

private:
    std::string build_payload(const std::string& b64_jpeg) const;
    struct ParsedVerdict {
        bool parse_ok = false;
        int persons = -1;
        int helmets = -1;
        int unhatted = -1;
        bool all_ok = true;
        bool is_real_violation = false;
        std::string raw_content;
    };

    void worker_loop();
    bool check_server_online() const;
    bool http_post_json(const std::string& path, const std::string& body, std::string& out_resp, std::string& out_err) const;
    static std::string base64_encode(const unsigned char* data, size_t len);
    static std::string decode_chunked_body(const std::string& raw);
    static std::string extract_openai_content(const std::string& http_json_body);
    static ParsedVerdict parse_verdict_json(const std::string& model_content);
    void save_confirmed_evidence(
        const VllmVerifyCandidate& cand,
        const ParsedVerdict& verdict,
        double latency_sec
    );
    void set_banner(const std::string& s);

    VllmVerifierConfig cfg_;
    ResultCallback callback_;
    std::thread worker_;
    mutable std::mutex q_mtx_;
    std::condition_variable q_cv_;
    std::deque<VllmVerifyCandidate> queue_;
    std::atomic<bool> running_{false};

    mutable std::mutex banner_mtx_;
    std::string latest_banner_ = "vLLM Verifier: Ready (Waiting for unhatted candidate)";

    std::atomic<uint64_t> submitted_{0};
    std::atomic<uint64_t> queue_dropped_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<uint64_t> confirmed_violations_{0};
    std::atomic<uint64_t> filtered_false_alarms_{0};
    std::atomic<uint64_t> failed_requests_{0};
};

}  // namespace helmet

#endif  // RK3588_VLLM_VERIFIER_HPP
