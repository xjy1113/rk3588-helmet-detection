#include "violation_dedup.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace helmet {

namespace {
using Clock = std::chrono::steady_clock;
const auto kStartTime = Clock::now();
}  // namespace

ViolationDeduplicator::ViolationDeduplicator(const DedupConfig& cfg)
    : cfg_(cfg) {}

double ViolationDeduplicator::now_sec() const {
    return std::chrono::duration<double>(Clock::now() - kStartTime).count();
}

float ViolationDeduplicator::compute_iou(const DetectionBox& a, const DetectionBox& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);

    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    if (inter <= 0.0f) return 0.0f;

    float area_a = std::max(1.0f, (a.x2 - a.x1) * (a.y2 - a.y1));
    float area_b = std::max(1.0f, (b.x2 - b.x1) * (b.y2 - b.y1));
    return inter / (area_a + area_b - inter);
}

bool ViolationDeduplicator::is_in_cooldown_zone(float cx_norm, float cy_norm, double cur_sec) const {
    float r2 = cfg_.zone_radius_norm * cfg_.zone_radius_norm;
    for (const auto& z : zones_) {
        if (cur_sec >= z.expire_sec) continue;
        float dx = cx_norm - z.cx_norm;
        float dy = cy_norm - z.cy_norm;
        if (dx * dx + dy * dy <= r2) {
            return true;
        }
    }
    return false;
}

cv::Mat ViolationDeduplicator::make_smart_context_crop(
    const cv::Mat& clean_bgr,
    const DetectionBox& target_box,
    const std::vector<DetectionBox>& all_boxes,
    int max_side
) {
    if (clean_bgr.empty()) return cv::Mat();

    const int img_w = clean_bgr.cols;
    const int img_h = clean_bgr.rows;

    // 聚合画面中当前目标及所有未戴帽目标的外接区域，确保多人同屏违规时一次裁剪能完整覆盖
    float min_x = target_box.x1;
    float min_y = target_box.y1;
    float max_x = target_box.x2;
    float max_y = target_box.y2;

    for (const auto& b : all_boxes) {
        if (b.class_id == CLS_HEAD_NO_HELMET) {
            min_x = std::min(min_x, b.x1);
            min_y = std::min(min_y, b.y1);
            max_x = std::max(max_x, b.x2);
            max_y = std::max(max_y, b.y2);
        }
    }

    float bw = std::max(24.0f, (target_box.x2 - target_box.x1));
    float bh = std::max(24.0f, (target_box.y2 - target_box.y1));

    // 向四周扩充充足人体上下文（上方留足头顶安全帽空间，下方包含肩部与上身工装特征）
    int x1 = static_cast<int>(std::floor(min_x - bw * 2.2f));
    int y1 = static_cast<int>(std::floor(min_y - bh * 1.8f));
    int x2 = static_cast<int>(std::ceil(max_x + bw * 2.2f));
    int y2 = static_cast<int>(std::ceil(max_y + bh * 4.0f));

    // 保证最小上下文视野不低于 560x420，避免过度局部特写丢失人体语义
    int min_crop_w = std::min(img_w, 560);
    int min_crop_h = std::min(img_h, 420);
    if (x2 - x1 < min_crop_w) {
        int pad = (min_crop_w - (x2 - x1)) / 2;
        x1 -= pad;
        x2 += pad;
    }
    if (y2 - y1 < min_crop_h) {
        int pad = (min_crop_h - (y2 - y1)) / 2;
        y1 -= pad;
        y2 += pad;
    }

    x1 = std::clamp(x1, 0, img_w - 1);
    y1 = std::clamp(y1, 0, img_h - 1);
    x2 = std::clamp(x2, x1 + 1, img_w);
    y2 = std::clamp(y2, y1 + 1, img_h);

    // 如果裁剪区域已经占全图面积 60% 以上，则直接使用全图缩放，保留完整现场视野
    double crop_ratio = static_cast<double>((x2 - x1) * (y2 - y1)) /
                        static_cast<double>(std::max(1, img_w * img_h));
    cv::Mat roi = (crop_ratio >= 0.60)
                      ? clean_bgr
                      : clean_bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1));

    int longest = std::max(roi.cols, roi.rows);
    if (max_side > 0 && longest > max_side) {
        double scale = static_cast<double>(max_side) / static_cast<double>(longest);
        cv::Mat resized;
        cv::resize(roi, resized, cv::Size(), scale, scale, cv::INTER_AREA);
        return resized;
    }
    return roi.clone();
}

void ViolationDeduplicator::update(
    const cv::Mat& clean_bgr,
    const FrameDetectionResult& det,
    std::vector<TrackedObject>& out_active_tracks,
    std::vector<VllmVerifyCandidate>& out_candidates
) {
    out_active_tracks.clear();
    out_candidates.clear();
    if (clean_bgr.empty()) return;

    std::lock_guard<std::mutex> lk(state_mtx_);
    const double cur_sec = now_sec();
    const float img_w = static_cast<float>(std::max(1, clean_bgr.cols));
    const float img_h = static_cast<float>(std::max(1, clean_bgr.rows));

    // 清理过期的空间冷却区
    zones_.erase(
        std::remove_if(zones_.begin(), zones_.end(), [&](const CooldownZone& z) {
            return cur_sec >= z.expire_sec;
        }),
        zones_.end()
    );

    const size_t num_tracks = tracks_.size();
    const size_t num_dets = det.boxes.size();

    struct MatchPair {
        size_t t_idx;
        size_t d_idx;
        float score;
    };
    std::vector<MatchPair> pairs;
    pairs.reserve(num_tracks * num_dets);

    for (size_t t = 0; t < num_tracks; ++t) {
        const auto& tr = tracks_[t];
        // 利用速度预测短暂丢失帧的位置
        float pred_shift_x = tr.vx * static_cast<float>(tr.missed_frames + 1);
        float pred_shift_y = tr.vy * static_cast<float>(tr.missed_frames + 1);
        DetectionBox pred_box = tr.box;
        pred_box.x1 += pred_shift_x;
        pred_box.x2 += pred_shift_x;
        pred_box.y1 += pred_shift_y;
        pred_box.y2 += pred_shift_y;

        float t_cx = 0.5f * (pred_box.x1 + pred_box.x2);
        float t_cy = 0.5f * (pred_box.y1 + pred_box.y2);
        float t_diag = std::hypot(pred_box.x2 - pred_box.x1, pred_box.y2 - pred_box.y1);
        t_diag = std::max(t_diag, 20.0f);

        for (size_t d = 0; d < num_dets; ++d) {
            const auto& db = det.boxes[d];
            float iou = compute_iou(pred_box, db);
            float d_cx = 0.5f * (db.x1 + db.x2);
            float d_cy = 0.5f * (db.y1 + db.y2);
            float center_dist = std::hypot(d_cx - t_cx, d_cy - t_cy);
            float dist_ratio = center_dist / t_diag;

            if (iou >= cfg_.match_iou_thres || dist_ratio <= cfg_.match_center_dist_ratio) {
                float assoc_score = iou + std::max(0.0f, 1.0f - dist_ratio * 0.5f);
                pairs.push_back({t, d, assoc_score});
            }
        }
    }

    std::sort(pairs.begin(), pairs.end(), [](const MatchPair& a, const MatchPair& b) {
        return a.score > b.score;
    });

    std::vector<bool> track_matched(num_tracks, false);
    std::vector<bool> det_matched(num_dets, false);

    for (const auto& p : pairs) {
        if (track_matched[p.t_idx] || det_matched[p.d_idx]) continue;
        track_matched[p.t_idx] = true;
        det_matched[p.d_idx] = true;

        auto& tr = tracks_[p.t_idx];
        const auto& db = det.boxes[p.d_idx];

        float old_cx = 0.5f * (tr.box.x1 + tr.box.x2);
        float old_cy = 0.5f * (tr.box.y1 + tr.box.y2);
        float new_cx = 0.5f * (db.x1 + db.x2);
        float new_cy = 0.5f * (db.y1 + db.y2);
        float dt_frames = static_cast<float>(tr.missed_frames + 1);
        tr.vx = 0.6f * tr.vx + 0.4f * ((new_cx - old_cx) / dt_frames);
        tr.vy = 0.6f * tr.vy + 0.4f * ((new_cy - old_cy) / dt_frames);

        tr.box = db;
        tr.missed_frames = 0;
        tr.seen_frames++;

        if (db.class_id == CLS_HEAD_NO_HELMET) {
            tr.unhatted_streak++;
            tr.recent_hatted_count = 0;

            float area = std::max(1.0f, (db.x2 - db.x1) * (db.y2 - db.y1));
            float quality = db.score * std::sqrt(area);
            if (!tr.has_triggered || (cur_sec - tr.last_trigger_sec >= cfg_.track_rearm_cooldown_sec)) {
                if (quality > tr.best_quality) {
                    tr.best_quality = quality;
                    tr.best_clean_frame = clean_bgr.clone();
                    tr.best_box = db;
                    tr.best_det_snapshot = det;
                }
            }
        } else {
            // 如果连续多帧检测到已规范戴好安全帽，自动重置该人员违规计数
            tr.recent_hatted_count++;
            if (tr.recent_hatted_count >= 4) {
                tr.unhatted_streak = 0;
                tr.best_quality = -1.0f;
                tr.best_clean_frame.release();
                if (tr.state == TrackVerifyState::CONFIRMED_ALARM) {
                    tr.state = TrackVerifyState::NORMAL;
                }
            }
        }
    }

    // 未匹配的旧轨迹增加 missed_frames
    for (size_t t = 0; t < num_tracks; ++t) {
        if (!track_matched[t]) {
            tracks_[t].missed_frames++;
        }
    }

    // 移除超时消失的旧轨迹
    tracks_.erase(
        std::remove_if(tracks_.begin(), tracks_.end(), [&](const InternalTrack& tr) {
            return tr.missed_frames > cfg_.max_missed_frames;
        }),
        tracks_.end()
    );

    // 未匹配的新检测框创建新 TrackID
    for (size_t d = 0; d < num_dets; ++d) {
        if (det_matched[d]) continue;
        const auto& db = det.boxes[d];

        InternalTrack tr;
        tr.id = next_track_id_++;
        tr.box = db;
        tr.seen_frames = 1;
        tr.missed_frames = 0;
        if (db.class_id == CLS_HEAD_NO_HELMET) {
            tr.unhatted_streak = 1;
            float area = std::max(1.0f, (db.x2 - db.x1) * (db.y2 - db.y1));
            tr.best_quality = db.score * std::sqrt(area);
            tr.best_clean_frame = clean_bgr.clone();
            tr.best_box = db;
            tr.best_det_snapshot = det;
        }
        tracks_.push_back(std::move(tr));
    }

    // 导出当前帧可见轨迹，并检查是否有轨迹满足三级去重条件、需要提交给 vLLM
    for (auto& tr : tracks_) {
        if (tr.missed_frames == 0) {
            TrackedObject obj;
            obj.track_id = tr.id;
            obj.box = tr.box;
            obj.total_seen_frames = tr.seen_frames;
            obj.unhatted_streak = tr.unhatted_streak;
            obj.missed_frames = tr.missed_frames;
            obj.verify_state = tr.state;
            out_active_tracks.push_back(obj);
        }

        if (tr.missed_frames > 0 || tr.unhatted_streak < cfg_.confirm_unhatted_frames) {
            continue;
        }

        // 第 2 级去重：同一 TrackID 在冷却时间内不重复送检
        if (tr.has_triggered && (cur_sec - tr.last_trigger_sec < cfg_.track_rearm_cooldown_sec)) {
            ++suppressed_count_;
            continue;
        }

        // 第 3 级去重：同一空间站位区域短时间内已触发过复核，防止遮挡重出换 ID 后重复轰炸大模型
        float cx_norm = (0.5f * (tr.box.x1 + tr.box.x2)) / img_w;
        float cy_norm = (0.5f * (tr.box.y1 + tr.box.y2)) / img_h;
        if (!tr.has_triggered && is_in_cooldown_zone(cx_norm, cy_norm, cur_sec)) {
            tr.has_triggered = true;
            tr.last_trigger_sec = cur_sec;
            ++suppressed_count_;
            continue;
        }

        // 通过全部 3 级去重过滤！打包最佳清晰干净帧提交异步 vLLM 复核
        const cv::Mat& src_clean = tr.best_clean_frame.empty() ? clean_bgr : tr.best_clean_frame;
        const DetectionBox& src_box = tr.best_clean_frame.empty() ? tr.box : tr.best_box;
        const FrameDetectionResult& src_det = tr.best_clean_frame.empty() ? det : tr.best_det_snapshot;

        VllmVerifyCandidate cand;
        cand.event_id = next_event_id_++;
        cand.track_id = tr.id;
        cand.target_box = src_box;
        cand.yolo_total_workers = src_det.total_workers;
        cand.yolo_helmet_count = src_det.helmet_count;
        cand.yolo_unhatted_count = src_det.head_no_helmet_count;
        cand.clean_full_bgr = src_clean.clone();
        cand.vllm_input_bgr = make_smart_context_crop(
            src_clean, src_box, src_det.boxes, cfg_.crop_max_side
        );

        tr.has_triggered = true;
        tr.last_trigger_sec = cur_sec;
        tr.state = TrackVerifyState::VERIFYING;
        tr.best_quality = -1.0f;
        tr.best_clean_frame.release();

        if (cfg_.zone_cooldown_sec > 0.0) {
            zones_.push_back({cx_norm, cy_norm, cur_sec + cfg_.zone_cooldown_sec});
        }

        out_candidates.push_back(std::move(cand));
    }
}

void ViolationDeduplicator::notify_vllm_result(int track_id, bool is_real_violation) {
    std::lock_guard<std::mutex> lk(state_mtx_);
    for (auto& tr : tracks_) {
        if (tr.id == track_id) {
            tr.state = is_real_violation ? TrackVerifyState::CONFIRMED_ALARM
                                         : TrackVerifyState::CLEARED_BY_VLLM;
            break;
        }
    }
}

cv::Mat ViolationDeduplicator::draw_tracked_scene(
    const cv::Mat& bgr_img,
    const FrameDetectionResult& det,
    const std::vector<TrackedObject>& tracks,
    double fps,
    const std::string& vllm_status_banner
) {
    cv::Mat vis = bgr_img.clone();

    for (const auto& t : tracks) {
        const auto& b = t.box;
        bool yolo_unhatted = (b.class_id == CLS_HEAD_NO_HELMET);

        cv::Scalar color;
        const char* state_tag = "";
        if (t.verify_state == TrackVerifyState::CONFIRMED_ALARM) {
            color = cv::Scalar(0, 0, 255);        // 深红：大模型已复核确认违规
            state_tag = " [vLLM:ALARM]";
        } else if (t.verify_state == TrackVerifyState::CLEARED_BY_VLLM) {
            color = cv::Scalar(200, 180, 0);      // 青蓝：大模型已判定为误报豁免
            state_tag = " [vLLM:CLEARED]";
        } else if (t.verify_state == TrackVerifyState::VERIFYING) {
            color = cv::Scalar(0, 165, 255);      // 橙色：正在等待后台大模型复核
            state_tag = " [Checking...]";
        } else {
            color = yolo_unhatted ? cv::Scalar(0, 60, 235) : cv::Scalar(0, 185, 0);
        }

        char label_buf[96];
        std::snprintf(
            label_buf,
            sizeof(label_buf),
            "ID:%d %s %.2f%s",
            t.track_id,
            yolo_unhatted ? "NO-HELMET" : "HELMET",
            b.score,
            state_tag
        );

        cv::Point p1(static_cast<int>(b.x1), static_cast<int>(b.y1));
        cv::Point p2(static_cast<int>(b.x2), static_cast<int>(b.y2));
        cv::rectangle(vis, p1, p2, color, 2);

        int baseline = 0;
        cv::Size tsize = cv::getTextSize(label_buf, cv::FONT_HERSHEY_SIMPLEX, 0.52, 2, &baseline);
        int ty1 = std::max(38, p1.y - tsize.height - 8);
        cv::rectangle(vis, cv::Point(p1.x, ty1), cv::Point(p1.x + tsize.width + 6, ty1 + tsize.height + 6), color, -1);
        cv::putText(
            vis,
            label_buf,
            cv::Point(p1.x + 3, ty1 + tsize.height + 2),
            cv::FONT_HERSHEY_SIMPLEX,
            0.52,
            cv::Scalar(255, 255, 255),
            2
        );
    }

    // 顶部 YOLO NPU 实时状态栏
    cv::Scalar banner_bg = det.is_alarm ? cv::Scalar(0, 0, 195) : cv::Scalar(0, 130, 0);
    cv::rectangle(vis, cv::Point(0, 0), cv::Point(vis.cols, 38), banner_bg, -1);

    char top_text[180];
    std::snprintf(
        top_text,
        sizeof(top_text),
        "NPU YOLO | Workers:%d Helmet:%d Unhatted:%d | NPU:%.1fms | FPS:%.1f",
        det.total_workers,
        det.helmet_count,
        det.head_no_helmet_count,
        det.npu_infer_ms,
        fps
    );
    cv::putText(vis, top_text, cv::Point(12, 26), cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(255, 255, 255), 2);

    // 底部 KS20 vLLM 大模型异步复核状态栏
    if (!vllm_status_banner.empty()) {
        int bar_h = 34;
        cv::rectangle(vis, cv::Point(0, vis.rows - bar_h), cv::Point(vis.cols, vis.rows), cv::Scalar(30, 30, 30), -1);
        cv::putText(
            vis,
            vllm_status_banner,
            cv::Point(12, vis.rows - 10),
            cv::FONT_HERSHEY_SIMPLEX,
            0.55,
            cv::Scalar(0, 230, 255),
            2
        );
    }

    return vis;
}

}  // namespace helmet
