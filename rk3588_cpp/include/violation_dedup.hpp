#ifndef RK3588_VIOLATION_DEDUP_HPP
#define RK3588_VIOLATION_DEDUP_HPP

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "helmet_detector.hpp"

namespace helmet {

struct DedupConfig {
    int confirm_unhatted_frames = 6;     // 连续/累计检出多少帧未戴帽才触发复核 (约 0.24 秒防抖)
    int max_missed_frames = 35;          // 目标短暂遮挡最大保留帧数 (25FPS 下约 1.4 秒不丢 ID)
    float match_iou_thres = 0.20f;       // 轨迹关联最小 IoU 阈值
    float match_center_dist_ratio = 1.6f;// 快速移动时允许的中心点距离/框尺寸比值
    double track_rearm_cooldown_sec = 60.0; // 同一 TrackID 触发复核后的冷却秒数 (60s 内不重复发给大模型)
    double zone_cooldown_sec = 30.0;     // 同一空间位置区域冷却秒数 (防止长时间遮挡换 ID 后原地重复上报)
    float zone_radius_norm = 0.12f;      // 空间去重半径 (占画面宽高的归一化比例 12%)
    int crop_max_side = 640;             // 发给 vLLM 的复核图最大边长 (既保留 1080P 局部细节又省 Token)
};

enum class TrackVerifyState {
    NORMAL = 0,          // 正常佩戴或尚未达到违规防抖帧数
    VERIFYING = 1,       // 已提交后台 vLLM 复核中
    CONFIRMED_ALARM = 2, // 经 vLLM 确认为真实未戴安全帽违规
    CLEARED_BY_VLLM = 3  // 经 vLLM 判定为 YOLO 误报 (已佩戴/非人头)，自动豁免抑制
};

struct TrackedObject {
    int track_id = 0;
    DetectionBox box;
    int total_seen_frames = 0;
    int unhatted_streak = 0;
    int missed_frames = 0;
    TrackVerifyState verify_state = TrackVerifyState::NORMAL;
};

struct VllmVerifyCandidate {
    uint64_t event_id = 0;
    int track_id = 0;
    DetectionBox target_box;
    int yolo_total_workers = 0;
    int yolo_helmet_count = 0;
    int yolo_unhatted_count = 0;
    cv::Mat clean_full_bgr;      // 最佳清晰帧的无画框干净全景原图
    cv::Mat annotated_full_bgr;  // 带跟踪 ID 与检测框的全景存证图
    cv::Mat vllm_input_bgr;      // 智能上下文扩边裁剪并缩放后的干净图 (专供发送给 vLLM)
};

class ViolationDeduplicator {
public:
    explicit ViolationDeduplicator(const DedupConfig& cfg = DedupConfig{});

    /**
     * 输入当前帧干净原图与 YOLO 检测结果：
     * 1. 更新所有目标的轨迹 ID (active_tracks)
     * 2. 对未戴安全帽目标进行多帧防抖、最佳清晰帧挑选、ID 冷却与空间区域去重
     * 3. 若产生需要交给大模型复核的新事件，将其填入 out_candidates
     */
    void update(
        const cv::Mat& clean_bgr,
        const FrameDetectionResult& det,
        std::vector<TrackedObject>& out_active_tracks,
        std::vector<VllmVerifyCandidate>& out_candidates
    );

    /**
     * 后台 vLLM 复核完成后回写状态（用于在实时画面上将对应人员框更新为“已确认违规”或“误报已豁免”）
     */
    void notify_vllm_result(int track_id, bool is_real_violation);

    /**
     * 在画面上绘制带 TrackID 与大模型复核状态的检测框及顶部状态栏
     */
    static cv::Mat draw_tracked_scene(
        const cv::Mat& bgr_img,
        const FrameDetectionResult& det,
        const std::vector<TrackedObject>& tracks,
        double fps,
        const std::string& vllm_status_banner
    );

    uint64_t total_dedup_suppressed() const { return suppressed_count_; }

private:
    struct InternalTrack {
        int id = 0;
        DetectionBox box{};
        float vx = 0.0f;
        float vy = 0.0f;
        int seen_frames = 0;
        int unhatted_streak = 0;
        int recent_hatted_count = 0;
        int missed_frames = 0;

        // 最佳清晰帧缓存 (在防抖窗口内挑选 score * sqrt(area) 最大的干净原图)
        float best_quality = -1.0f;
        cv::Mat best_clean_frame;
        DetectionBox best_box{};
        FrameDetectionResult best_det_snapshot{};

        // 去重与复核状态
        TrackVerifyState state = TrackVerifyState::NORMAL;
        bool has_triggered = false;
        double last_trigger_sec = -1e9;
    };

    struct CooldownZone {
        float cx_norm = 0.0f;
        float cy_norm = 0.0f;
        double expire_sec = 0.0;
    };

    static float compute_iou(const DetectionBox& a, const DetectionBox& b);
    static cv::Mat make_smart_context_crop(
        const cv::Mat& clean_bgr,
        const DetectionBox& target_box,
        const std::vector<DetectionBox>& all_boxes,
        int max_side
    );
    double now_sec() const;
    bool is_in_cooldown_zone(float cx_norm, float cy_norm, double cur_sec) const;

    DedupConfig cfg_;
    int next_track_id_ = 1;
    uint64_t next_event_id_ = 1;
    uint64_t suppressed_count_ = 0;

    mutable std::mutex state_mtx_;
    std::vector<InternalTrack> tracks_;
    std::vector<CooldownZone> zones_;
};

}  // namespace helmet

#endif  // RK3588_VIOLATION_DEDUP_HPP
