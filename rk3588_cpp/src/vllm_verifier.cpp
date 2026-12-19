#include "vllm_verifier.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

namespace helmet {

namespace {

using Clock = std::chrono::steady_clock;

std::string make_now_str() {
    std::time_t now = std::time(nullptr);
    std::tm tm_now{};
    localtime_r(&now, &tm_now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_now);
    return std::string(buf);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

bool extract_int_field(const std::string& s, const std::string& key, int& out_val) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size() || (!std::isdigit(static_cast<unsigned char>(s[pos])) && s[pos] != '-')) {
        return false;
    }
    out_val = std::atoi(s.c_str() + pos);
    return true;
}

bool extract_bool_field(const std::string& s, const std::string& key, bool& out_val) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (s.compare(pos, 4, "true") == 0 || s.compare(pos, 4, "True") == 0) {
        out_val = true;
        return true;
    }
    if (s.compare(pos, 5, "false") == 0 || s.compare(pos, 5, "False") == 0) {
        out_val = false;
        return true;
    }
    return false;
}

}  // namespace

VllmAsyncVerifier::VllmAsyncVerifier(const VllmVerifierConfig& cfg)
    : cfg_(cfg) {}

VllmAsyncVerifier::~VllmAsyncVerifier() {
    stop();
}

bool VllmAsyncVerifier::start(ResultCallback cb) {
    if (running_.exchange(true)) return true;
    callback_ = std::move(cb);

    if (!cfg_.save_dir.empty() && cfg_.save_dir != "none") {
        fs::create_directories(cfg_.save_dir);
    }

    if (check_server_online()) {
        std::cout << "[vLLM复核] 已连通大模型服务 http://" << cfg_.host << ":" << cfg_.port
                  << " (模型: " << cfg_.model_name << ")\n";
        set_banner("vLLM (" + cfg_.model_name + "): Online & Standing By");
    } else {
        std::cerr << "[vLLM警告] 暂未连通 http://" << cfg_.host << ":" << cfg_.port
                  << "，后台将在触发事件时自动重试连接。\n";
        set_banner("vLLM: Offline (Will retry automatically on event)");
    }

    worker_ = std::thread(&VllmAsyncVerifier::worker_loop, this);
    return true;
}

void VllmAsyncVerifier::stop() {
    if (running_.exchange(false)) {
        q_cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
    }
}

bool VllmAsyncVerifier::enqueue(VllmVerifyCandidate&& cand) {
    if (!running_.load()) return false;

    {
        std::lock_guard<std::mutex> lk(q_mtx_);
        if (queue_.size() >= cfg_.max_queue_size) {
            // 队列满时丢弃最老的待检项，优先保证最新实时画面的复核时效性
            queue_.pop_front();
            queue_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        queue_.push_back(std::move(cand));
        submitted_.fetch_add(1, std::memory_order_relaxed);
    }
    q_cv_.notify_one();
    return true;
}

std::string VllmAsyncVerifier::latest_banner_text() const {
    std::lock_guard<std::mutex> lk(banner_mtx_);
    return latest_banner_;
}

void VllmAsyncVerifier::set_banner(const std::string& s) {
    std::lock_guard<std::mutex> lk(banner_mtx_);
    latest_banner_ = s;
}

VllmVerifyStats VllmAsyncVerifier::stats() const {
    VllmVerifyStats st;
    st.submitted = submitted_.load();
    st.queue_dropped = queue_dropped_.load();
    st.completed = completed_.load();
    st.confirmed_violations = confirmed_violations_.load();
    st.filtered_false_alarms = filtered_false_alarms_.load();
    st.failed_requests = failed_requests_.load();
    return st;
}

std::string VllmAsyncVerifier::base64_encode(const unsigned char* data, size_t len) {
    static const char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);

    for (size_t i = 0; i < len; i += 3) {
        uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < len) n |= static_cast<uint32_t>(data[i + 1]) << 8;
        if (i + 2 < len) n |= static_cast<uint32_t>(data[i + 2]);

        out.push_back(kTable[(n >> 18) & 0x3F]);
        out.push_back(kTable[(n >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTable[(n >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTable[n & 0x3F] : '=');
    }
    return out;
}

std::string VllmAsyncVerifier::decode_chunked_body(const std::string& raw) {
    std::string out;
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t line_end = raw.find("\r\n", pos);
        if (line_end == std::string::npos) break;
        std::string hex_len = raw.substr(pos, line_end - pos);
        size_t semi = hex_len.find(';');
        if (semi != std::string::npos) hex_len = hex_len.substr(0, semi);
        size_t chunk_len = 0;
        try {
            chunk_len = std::stoul(hex_len, nullptr, 16);
        } catch (...) {
            return raw;
        }
        pos = line_end + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.size()) {
            out.append(raw, pos, raw.size() - pos);
            break;
        }
        out.append(raw, pos, chunk_len);
        pos += chunk_len + 2;
    }
    return out;
}

bool VllmAsyncVerifier::http_post_json(
    const std::string& path,
    const std::string& body,
    std::string& out_resp,
    std::string& out_err
) const {
    out_resp.clear();
    out_err.clear();

    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;

    addrinfo* res = nullptr;
    std::string port_str = std::to_string(cfg_.port);
    if (::getaddrinfo(cfg_.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        out_err = "DNS/IP 解析失败: " + cfg_.host;
        return false;
    }

    int fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (fd < 0) {
        ::freeaddrinfo(res);
        out_err = "创建 socket 失败";
        return false;
    }

    timeval tv{};
    tv.tv_sec = cfg_.http_timeout_sec;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    if (::connect(fd, res->ai_addr, res->ai_addrlen) < 0) {
        ::freeaddrinfo(res);
        ::close(fd);
        out_err = "连接 vLLM 服务端口失败 (" + cfg_.host + ":" + port_str + ")";
        return false;
    }
    ::freeaddrinfo(res);

    std::string req;
    if (body.empty()) {
        req = "GET " + path + " HTTP/1.1\r\n"
              "Host: " + cfg_.host + ":" + port_str + "\r\n"
              "Connection: close\r\n\r\n";
    } else {
        req = "POST " + path + " HTTP/1.1\r\n"
              "Host: " + cfg_.host + ":" + port_str + "\r\n"
              "Content-Type: application/json\r\n"
              "Content-Length: " + std::to_string(body.size()) + "\r\n"
              "Connection: close\r\n\r\n";
        req += body;
    }

    size_t total_sent = 0;
    while (total_sent < req.size()) {
        ssize_t n = ::send(fd, req.data() + total_sent, req.size() - total_sent, MSG_NOSIGNAL);
        if (n <= 0) {
            ::close(fd);
            out_err = "发送 HTTP 请求中断";
            return false;
        }
        total_sent += static_cast<size_t>(n);
    }

    std::string raw_http;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            raw_http.append(buf, static_cast<size_t>(n));
        } else {
            break;
        }
    }
    ::close(fd);

    size_t hdr_end = raw_http.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        out_err = "未收到合法的 HTTP 响应头";
        return false;
    }

    std::string headers = raw_http.substr(0, hdr_end);
    std::string http_body = raw_http.substr(hdr_end + 4);

    if (headers.find(" 200 ") == std::string::npos) {
        out_err = "HTTP 非 200 状态: " + headers.substr(0, headers.find("\r\n")) + " | " + http_body;
        return false;
    }

    std::string lower_hdr = headers;
    std::transform(lower_hdr.begin(), lower_hdr.end(), lower_hdr.begin(), ::tolower);
    if (lower_hdr.find("transfer-encoding: chunked") != std::string::npos) {
        out_resp = decode_chunked_body(http_body);
    } else {
        out_resp = std::move(http_body);
    }
    return true;
}

bool VllmAsyncVerifier::check_server_online() const {
    std::string resp, err;
    return http_post_json("/v1/models", "", resp, err);
}

bool VllmAsyncVerifier::ping() const {
    return check_server_online();
}

std::string VllmAsyncVerifier::build_payload(const std::string& b64) const {
    // 使用极速紧凑 JSON 提示词 + 关闭 enable_thinking，单次复核最快仅需数秒
    // （线上异步复核与离线评测共用此函数，保证提示词完全一致）
    std::string prompt =
        "检查图中人员是否佩戴安全帽。仅输出紧凑JSON，禁止任何多余字符或代码块："
        "{\\\"p\\\":总人数,\\\"h\\\":戴帽数,\\\"u\\\":未戴数,\\\"ok\\\":true或false}";

    return
        "{\"model\":\"" + cfg_.model_name + "\","
        "\"messages\":[{\"role\":\"user\",\"content\":["
        "{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64," + b64 + "\"}},"
        "{\"type\":\"text\",\"text\":\"" + prompt + "\"}"
        "]}],"
        "\"temperature\":0.0,"
        "\"max_tokens\":64,"
        "\"chat_template_kwargs\":{\"enable_thinking\":false}}";
}

VllmSyncResult VllmAsyncVerifier::verify_sync(const cv::Mat& bgr) const {
    VllmSyncResult r;
    if (bgr.empty()) {
        r.error = "输入图像为空";
        return r;
    }

    std::vector<uchar> jpg_buf;
    std::vector<int> enc_params = {cv::IMWRITE_JPEG_QUALITY, cfg_.jpeg_quality};
    if (!cv::imencode(".jpg", bgr, jpg_buf, enc_params)) {
        r.error = "JPEG 编码失败";
        return r;
    }
    std::string payload = build_payload(base64_encode(jpg_buf.data(), jpg_buf.size()));

    auto t0 = Clock::now();
    std::string http_resp;
    r.request_ok = http_post_json("/v1/chat/completions", payload, http_resp, r.error);
    r.latency_sec = std::chrono::duration<double>(Clock::now() - t0).count();
    if (!r.request_ok) return r;

    extract_int_field(http_resp, "prompt_tokens", r.prompt_tokens);
    extract_int_field(http_resp, "completion_tokens", r.completion_tokens);

    ParsedVerdict v = parse_verdict_json(extract_openai_content(http_resp));
    r.parse_ok = v.parse_ok;
    r.is_real_violation = v.is_real_violation;
    r.persons = v.persons;
    r.helmets = v.helmets;
    r.unhatted = v.unhatted;
    r.raw_content = v.raw_content;
    if (!r.parse_ok) r.error = "模型输出无法解析";
    return r;
}

std::string VllmAsyncVerifier::extract_openai_content(const std::string& body) {
    // 定位 choices[0].message.content 字符串并处理转义字符
    size_t msg_pos = body.find("\"message\"");
    size_t search_from = (msg_pos != std::string::npos) ? msg_pos : 0;
    size_t key_pos = body.find("\"content\"", search_from);
    if (key_pos == std::string::npos) return "";

    size_t colon = body.find(':', key_pos + 9);
    if (colon == std::string::npos) return "";

    size_t q_start = colon + 1;
    while (q_start < body.size() && std::isspace(static_cast<unsigned char>(body[q_start]))) {
        ++q_start;
    }
    if (q_start >= body.size() || body[q_start] != '\"') return "";
    ++q_start;

    std::string out;
    bool esc = false;
    for (size_t i = q_start; i < body.size(); ++i) {
        char c = body[i];
        if (esc) {
            switch (c) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(c); break;
            }
            esc = false;
        } else if (c == '\\') {
            esc = true;
        } else if (c == '\"') {
            break;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

VllmAsyncVerifier::ParsedVerdict VllmAsyncVerifier::parse_verdict_json(const std::string& content) {
    ParsedVerdict v;
    v.raw_content = content;

    // 截取模型回复中的 { ... } 核心 JSON 片段（兼容包裹了 ```json 的情况）
    size_t lbrace = content.find('{');
    size_t rbrace = content.rfind('}');
    if (lbrace == std::string::npos || rbrace == std::string::npos || rbrace <= lbrace) {
        // JSON 未闭合（例如被 max_tokens 截断），标记解析失败以触发重试，避免静默放行
        return v;
    }
    std::string sub = content.substr(lbrace, rbrace - lbrace + 1);

    bool has_p = extract_int_field(sub, "p", v.persons) || extract_int_field(sub, "person_count", v.persons);
    bool has_h = extract_int_field(sub, "h", v.helmets) || extract_int_field(sub, "helmet_count", v.helmets);
    bool has_u = extract_int_field(sub, "u", v.unhatted) || extract_int_field(sub, "unprotected_head_count", v.unhatted);
    bool has_ok = extract_bool_field(sub, "ok", v.all_ok) || extract_bool_field(sub, "all_wearing_helmet", v.all_ok);

    if (has_u) {
        v.parse_ok = true;
        v.is_real_violation = (v.unhatted > 0);
    } else if (has_p && has_h && v.persons > v.helmets) {
        // 安全兜底：缺失 u 但总人数 > 戴帽数（如 {"p":13,"h":0,"ok":true}），按存在违规处理
        v.parse_ok = true;
        v.unhatted = v.persons - v.helmets;
        v.is_real_violation = true;
    } else if (has_ok && !v.all_ok && v.persons != 0) {
        v.parse_ok = true;
        v.is_real_violation = true;
    }
    // 其余缺失关键字段 u 的情况保持 parse_ok=false（触发重试或安全告警），绝不默认判为合规
    return v;
}

void VllmAsyncVerifier::save_confirmed_evidence(
    const VllmVerifyCandidate& cand,
    const ParsedVerdict& verdict,
    double latency_sec
) {
    if (cfg_.save_dir.empty() || cfg_.save_dir == "none") return;

    std::string ts = make_now_str();
    char prefix[160];
    std::snprintf(
        prefix,
        sizeof(prefix),
        "%s/confirmed_%s_ev%llu_id%d_u%d",
        cfg_.save_dir.c_str(),
        ts.c_str(),
        static_cast<unsigned long long>(cand.event_id),
        cand.track_id,
        std::max(1, verdict.unhatted)
    );

    std::string full_img_path = std::string(prefix) + ".jpg";
    std::string crop_img_path = std::string(prefix) + "_crop.jpg";
    std::string json_path = std::string(prefix) + ".json";

    // 在干净全景图上绘制正式确认告警标记框
    cv::Mat evidence = cand.clean_full_bgr.clone();
    if (!evidence.empty()) {
        cv::Point p1(static_cast<int>(cand.target_box.x1), static_cast<int>(cand.target_box.y1));
        cv::Point p2(static_cast<int>(cand.target_box.x2), static_cast<int>(cand.target_box.y2));
        cv::rectangle(evidence, p1, p2, cv::Scalar(0, 0, 255), 3);

        cv::rectangle(evidence, cv::Point(0, 0), cv::Point(evidence.cols, 42), cv::Scalar(0, 0, 210), -1);
        char hdr[180];
        std::snprintf(
            hdr,
            sizeof(hdr),
            "CONFIRMED BY vLLM | Track ID:%d | Persons:%d Helmet:%d Unhatted:%d | %.2fs",
            cand.track_id,
            verdict.persons,
            verdict.helmets,
            verdict.unhatted,
            latency_sec
        );
        cv::putText(evidence, hdr, cv::Point(12, 28), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(255, 255, 255), 2);
        cv::imwrite(full_img_path, evidence);
    }

    if (!cand.vllm_input_bgr.empty()) {
        cv::imwrite(crop_img_path, cand.vllm_input_bgr);
    }

    std::ofstream ofs(json_path);
    if (ofs.is_open()) {
        ofs << "{\n"
            << "  \"timestamp\": \"" << ts << "\",\n"
            << "  \"event_id\": " << cand.event_id << ",\n"
            << "  \"track_id\": " << cand.track_id << ",\n"
            << "  \"yolo_unhatted_count\": " << cand.yolo_unhatted_count << ",\n"
            << "  \"vllm_persons\": " << verdict.persons << ",\n"
            << "  \"vllm_helmets\": " << verdict.helmets << ",\n"
            << "  \"vllm_unhatted\": " << verdict.unhatted << ",\n"
            << "  \"vllm_confirmed_violation\": true,\n"
            << "  \"vllm_latency_sec\": " << latency_sec << ",\n"
            << "  \"vllm_raw_output\": \"" << json_escape(verdict.raw_content) << "\",\n"
            << "  \"scene_image\": \"" << full_img_path << "\",\n"
            << "  \"crop_image\": \"" << crop_img_path << "\"\n"
            << "}\n";
    }

    std::cout << "  >>> [vLLM复核确认违规!] Track#" << cand.track_id
              << " | 耗时 " << latency_sec << "s"
              << " | 大模型判定: 总人数=" << verdict.persons
              << ", 戴帽=" << verdict.helmets
              << ", 未戴帽=" << verdict.unhatted
              << " | 证据已存盘: " << full_img_path << "\n";
}

void VllmAsyncVerifier::worker_loop() {
    while (running_.load()) {
        VllmVerifyCandidate cand;
        {
            std::unique_lock<std::mutex> lk(q_mtx_);
            q_cv_.wait(lk, [&]() { return !running_.load() || !queue_.empty(); });
            if (!running_.load() && queue_.empty()) break;
            cand = std::move(queue_.front());
            queue_.pop_front();
        }

        if (cand.vllm_input_bgr.empty()) continue;

        char checking_msg[128];
        std::snprintf(checking_msg, sizeof(checking_msg), "vLLM Checking Track ID:%d (Event #%llu)...",
                      cand.track_id, static_cast<unsigned long long>(cand.event_id));
        set_banner(checking_msg);

        std::vector<uchar> jpg_buf;
        std::vector<int> enc_params = {cv::IMWRITE_JPEG_QUALITY, cfg_.jpeg_quality};
        if (!cv::imencode(".jpg", cand.vllm_input_bgr, jpg_buf, enc_params)) {
            continue;
        }
        std::string b64 = base64_encode(jpg_buf.data(), jpg_buf.size());
        std::string payload = build_payload(b64);

        auto t0 = Clock::now();
        std::string http_resp, http_err;
        bool ok = http_post_json("/v1/chat/completions", payload, http_resp, http_err);
        double dt_sec = std::chrono::duration<double>(Clock::now() - t0).count();

        if (!ok) {
            failed_requests_.fetch_add(1, std::memory_order_relaxed);
            std::cerr << "  [vLLM请求失败] Track#" << cand.track_id << ": " << http_err << "\n";
            set_banner("vLLM Error: " + http_err.substr(0, 60));
            continue;
        }

        completed_.fetch_add(1, std::memory_order_relaxed);
        std::string content = extract_openai_content(http_resp);
        ParsedVerdict verdict = parse_verdict_json(content);

        if (!verdict.parse_ok) {
            failed_requests_.fetch_add(1, std::memory_order_relaxed);
            std::cerr << "  [vLLM解析异常] Track#" << cand.track_id << " 原始返回: " << content << "\n";
            continue;
        }

        if (callback_) {
            callback_(cand.track_id, verdict.is_real_violation);
        }

        char done_banner[180];
        if (verdict.is_real_violation) {
            confirmed_violations_.fetch_add(1, std::memory_order_relaxed);
            save_confirmed_evidence(cand, verdict, dt_sec);
            std::snprintf(
                done_banner,
                sizeof(done_banner),
                "vLLM Last [Track#%d]: CONFIRMED NO-HELMET (p=%d, h=%d, u=%d | %.1fs)",
                cand.track_id, verdict.persons, verdict.helmets, verdict.unhatted, dt_sec
            );
        } else {
            filtered_false_alarms_.fetch_add(1, std::memory_order_relaxed);
            std::cout << "  --- [vLLM拦截YOLO误报] Track#" << cand.track_id
                      << " | 耗时 " << dt_sec << "s"
                      << " | 大模型判定合规/非违规 (p=" << verdict.persons
                      << ", h=" << verdict.helmets << ", u=" << verdict.unhatted << ")，已豁免抑制！\n";
            std::snprintf(
                done_banner,
                sizeof(done_banner),
                "vLLM Last [Track#%d]: FALSE ALARM FILTERED (p=%d, h=%d, u=%d | %.1fs)",
                cand.track_id, verdict.persons, verdict.helmets, verdict.unhatted, dt_sec
            );
        }
        set_banner(done_banner);
    }
}

}  // namespace helmet
