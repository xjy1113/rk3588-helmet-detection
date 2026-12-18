#include "postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace helmet {

namespace {

inline float clamp_f32(float val, float min_v, float max_v) {
    return val < min_v ? min_v : (val > max_v ? max_v : val);
}

inline int8_t qnt_f32_to_affine_floor(float f32, int32_t zp, float scale) {
    float dst_val = (f32 / scale) + static_cast<float>(zp);
    int32_t res = static_cast<int32_t>(std::floor(dst_val));
    if (res < -128) return -128;
    if (res > 127) return 127;
    return static_cast<int8_t>(res);
}

inline float deqnt_affine_to_f32(int8_t qnt, int32_t zp, float scale) {
    return (static_cast<float>(qnt) - static_cast<float>(zp)) * scale;
}

// 解码单个候选锚点的 64 维 (4 * 16) DFL 分布为 4 个方向网格偏移 (left, top, right, bottom)
inline void decode_dfl_single_anchor_i8(
    const int8_t* box_buf,
    int offset,
    int grid_len,
    int32_t box_zp,
    float box_scale,
    float out_dist[4]
) {
    for (int side = 0; side < 4; ++side) {
        float vals[DFL_REG_MAX];
        float max_v = -1e30f;
        int base_ch = side * DFL_REG_MAX;
        for (int b = 0; b < DFL_REG_MAX; ++b) {
            float v = deqnt_affine_to_f32(box_buf[(base_ch + b) * grid_len + offset], box_zp, box_scale);
            vals[b] = v;
            if (v > max_v) max_v = v;
        }
        float exp_sum = 0.0f;
        float weighted_sum = 0.0f;
        for (int b = 0; b < DFL_REG_MAX; ++b) {
            float e = std::exp(vals[b] - max_v);
            exp_sum += e;
            weighted_sum += e * static_cast<float>(b);
        }
        out_dist[side] = weighted_sum / exp_sum;
    }
}

inline void decode_dfl_single_anchor_f32(
    const float* box_buf,
    int offset,
    int grid_len,
    float out_dist[4]
) {
    for (int side = 0; side < 4; ++side) {
        float vals[DFL_REG_MAX];
        float max_v = -1e30f;
        int base_ch = side * DFL_REG_MAX;
        for (int b = 0; b < DFL_REG_MAX; ++b) {
            float v = box_buf[(base_ch + b) * grid_len + offset];
            vals[b] = v;
            if (v > max_v) max_v = v;
        }
        float exp_sum = 0.0f;
        float weighted_sum = 0.0f;
        for (int b = 0; b < DFL_REG_MAX; ++b) {
            float e = std::exp(vals[b] - max_v);
            exp_sum += e;
            weighted_sum += e * static_cast<float>(b);
        }
        out_dist[side] = weighted_sum / exp_sum;
    }
}

inline float compute_iou(const DetectionBox& a, const DetectionBox& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);

    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    if (inter <= 0.0f) return 0.0f;

    float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-6f);
}

void class_aware_nms(
    std::vector<DetectionBox>& candidates,
    float nms_thres,
    int max_det,
    std::vector<DetectionBox>& out_boxes
) {
    out_boxes.clear();
    if (candidates.empty()) return;

    std::sort(candidates.begin(), candidates.end(), [](const DetectionBox& a, const DetectionBox& b) {
        return a.score > b.score;
    });

    std::vector<bool> suppressed(candidates.size(), false);
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;
        out_boxes.push_back(candidates[i]);
        if (static_cast<int>(out_boxes.size()) >= max_det) break;

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;
            if (candidates[i].class_id != candidates[j].class_id) continue;
            if (compute_iou(candidates[i], candidates[j]) > nms_thres) {
                suppressed[j] = true;
            }
        }
    }
}

}  // namespace

const char* get_class_name(int class_id) {
    switch (class_id) {
        case CLS_HEAD_NO_HELMET:
            return "head";
        case CLS_HELMET_SAFE:
            return "helmet";
        default:
            return "unknown";
    }
}

void postprocess_9branch(
    const rknn_output* outputs,
    const std::vector<rknn_tensor_attr>& output_attrs,
    const LetterboxInfo& lb,
    float conf_thres,
    float nms_thres,
    std::vector<DetectionBox>& out_boxes,
    int max_det
) {
    std::vector<DetectionBox> candidates;
    candidates.reserve(128);

    // 3 个检测尺度分支：P3 (80x80, stride=8), P4 (40x40, stride=16), P5 (20x20, stride=32)
    constexpr int NUM_BRANCHES = 3;
    for (int branch = 0; branch < NUM_BRANCHES; ++branch) {
        int box_idx = branch * 3 + 0;
        int cls_idx = branch * 3 + 1;
        int sum_idx = branch * 3 + 2;

        const auto& box_attr = output_attrs[box_idx];
        const auto& cls_attr = output_attrs[cls_idx];
        const auto& sum_attr = output_attrs[sum_idx];

        // NCHW 维度: dims[0]=1, dims[1]=C, dims[2]=H, dims[3]=W
        int gh = static_cast<int>(box_attr.dims[2]);
        int gw = static_cast<int>(box_attr.dims[3]);
        int grid_len = gh * gw;
        float stride = static_cast<float>(lb.model_h) / static_cast<float>(gh);

        bool box_is_i8 = (outputs[box_idx].want_float == 0);
        bool cls_is_i8 = (outputs[cls_idx].want_float == 0);
        bool sum_is_i8 = (outputs[sum_idx].want_float == 0);

        // 预先将浮点阈值换算为 INT8 整数阈值，避免在循环内做浮点转换
        int8_t sum_thres_i8 = sum_is_i8 ? qnt_f32_to_affine_floor(conf_thres, sum_attr.zp, sum_attr.scale) : 0;
        int8_t cls_thres_i8 = cls_is_i8 ? qnt_f32_to_affine_floor(conf_thres, cls_attr.zp, cls_attr.scale) : 0;

        const int8_t* sum_i8 = sum_is_i8 ? static_cast<const int8_t*>(outputs[sum_idx].buf) : nullptr;
        const float* sum_f32 = sum_is_i8 ? nullptr : static_cast<const float*>(outputs[sum_idx].buf);

        const int8_t* cls_i8 = cls_is_i8 ? static_cast<const int8_t*>(outputs[cls_idx].buf) : nullptr;
        const float* cls_f32 = cls_is_i8 ? nullptr : static_cast<const float*>(outputs[cls_idx].buf);

        const int8_t* box_i8 = box_is_i8 ? static_cast<const int8_t*>(outputs[box_idx].buf) : nullptr;
        const float* box_f32 = box_is_i8 ? nullptr : static_cast<const float*>(outputs[box_idx].buf);

        for (int y = 0; y < gh; ++y) {
            int row_offset = y * gw;
            for (int x = 0; x < gw; ++x) {
                int offset = row_offset + x;

                // 第一道极速关卡：利用 score_sum 直接跳过背景像素（省去 99%+ 网格的类别遍历与 DFL 解码）
                if (sum_is_i8) {
                    if (sum_i8[offset] < sum_thres_i8) continue;
                } else {
                    if (sum_f32[offset] < conf_thres) continue;
                }

                // 第二道关卡：查找当前锚点得分最高的类别（或支持同锚点多标签）
                int best_cls = -1;
                float best_score = -1.0f;

                if (cls_is_i8) {
                    int8_t max_q = -128;
                    for (int c = 0; c < OBJ_CLASS_NUM; ++c) {
                        int8_t q = cls_i8[c * grid_len + offset];
                        if (q >= cls_thres_i8 && q > max_q) {
                            max_q = q;
                            best_cls = c;
                        }
                    }
                    if (best_cls < 0) continue;
                    best_score = deqnt_affine_to_f32(max_q, cls_attr.zp, cls_attr.scale);
                } else {
                    for (int c = 0; c < OBJ_CLASS_NUM; ++c) {
                        float sc = cls_f32[c * grid_len + offset];
                        if (sc > best_score) {
                            best_score = sc;
                            best_cls = c;
                        }
                    }
                }

                if (best_cls < 0 || best_score < conf_thres) continue;

                // 第三道：仅对通过阈值筛选的极少数前景框解码 64 维 DFL
                float dist[4];
                if (box_is_i8) {
                    decode_dfl_single_anchor_i8(box_i8, offset, grid_len, box_attr.zp, box_attr.scale, dist);
                } else {
                    decode_dfl_single_anchor_f32(box_f32, offset, grid_len, dist);
                }

                float cx = static_cast<float>(x) + 0.5f;
                float cy = static_cast<float>(y) + 0.5f;
                float bx1 = (cx - dist[0]) * stride;
                float by1 = (cy - dist[1]) * stride;
                float bx2 = (cx + dist[2]) * stride;
                float by2 = (cy + dist[3]) * stride;

                // 逆 Letterbox 映射回原图坐标
                DetectionBox det;
                det.x1 = clamp_f32((bx1 - static_cast<float>(lb.pad_left)) / lb.scale, 0.0f, static_cast<float>(lb.orig_w));
                det.y1 = clamp_f32((by1 - static_cast<float>(lb.pad_top)) / lb.scale, 0.0f, static_cast<float>(lb.orig_h));
                det.x2 = clamp_f32((bx2 - static_cast<float>(lb.pad_left)) / lb.scale, 0.0f, static_cast<float>(lb.orig_w));
                det.y2 = clamp_f32((by2 - static_cast<float>(lb.pad_top)) / lb.scale, 0.0f, static_cast<float>(lb.orig_h));
                if (det.x2 <= det.x1 || det.y2 <= det.y1) continue;

                det.score = best_score;
                det.class_id = best_cls;
                det.class_name = get_class_name(best_cls);
                candidates.push_back(det);
            }
        }
    }

    class_aware_nms(candidates, nms_thres, max_det, out_boxes);
}

}  // namespace helmet
