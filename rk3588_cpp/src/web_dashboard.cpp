#include "web_dashboard.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace fs = std::filesystem;

namespace helmet {

namespace {

std::string json_escape_str(const std::string& s) {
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

std::string extract_json_string_val(const std::string& src, const std::string& key) {
    std::string pat = "\"" + key + "\"";
    size_t pos = src.find(pat);
    if (pos == std::string::npos) return "";
    size_t colon = src.find(':', pos + pat.size());
    if (colon == std::string::npos) return "";
    size_t q1 = src.find('\"', colon + 1);
    if (q1 == std::string::npos) return "";
    ++q1;
    std::string out;
    bool esc = false;
    for (size_t i = q1; i < src.size(); ++i) {
        char c = src[i];
        if (esc) {
            out.push_back(c);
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

std::string extract_json_number_raw(const std::string& src, const std::string& key, const std::string& def_val = "0") {
    std::string pat = "\"" + key + "\"";
    size_t pos = src.find(pat);
    if (pos == std::string::npos) return def_val;
    size_t colon = src.find(':', pos + pat.size());
    if (colon == std::string::npos) return def_val;
    size_t p = colon + 1;
    while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
    size_t end = p;
    while (end < src.size() && (std::isdigit(static_cast<unsigned char>(src[end])) || src[end] == '.' || src[end] == '-')) {
        ++end;
    }
    return (end > p) ? src.substr(p, end - p) : def_val;
}

std::string format_timestamp_readable(const std::string& ts) {
    // 将 "20261218_214530" 格式化为 "2026-12-18 21:45:30"
    if (ts.size() == 15 && ts[8] == '_') {
        return ts.substr(0, 4) + "-" + ts.substr(4, 2) + "-" + ts.substr(6, 2) +
               " " + ts.substr(9, 2) + ":" + ts.substr(11, 2) + ":" + ts.substr(13, 2);
    }
    return ts;
}

bool is_safe_filename(const std::string& name) {
    if (name.empty() || name.size() > 180) return false;
    if (name.find("..") != std::string::npos || name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
        return false;
    }
    for (char c : name) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) {
            return false;
        }
    }
    return true;
}

const char* kDashboardHtml = R"HTML(<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>安全帽违规智能复核监控平台 (RK3588 NPU + KS20 vLLM)</title>
<style>
  :root {
    --bg: #0b0f17;
    --panel: #131a27;
    --card: #192233;
    --border: #28354d;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #3b82f6;
    --danger: #ef4444;
    --danger-bg: rgba(239, 68, 68, 0.14);
    --success: #10b981;
    --cyan: #06b6d4;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    background: linear-gradient(90deg, #101829 0%, #162238 100%);
    border-bottom: 1px solid var(--border);
    padding: 14px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .live-dot {
    width: 11px; height: 11px;
    border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 10px var(--success);
    animation: pulse 1.8s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.88); }
  }
  .brand h1 { font-size: 18px; font-weight: 600; letter-spacing: 0.3px; }
  .brand .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
  .tab-group {
    display: flex;
    gap: 8px;
    background: #0d131f;
    padding: 4px;
    border-radius: 8px;
    border: 1px solid var(--border);
  }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: none;
    padding: 7px 15px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.15s;
  }
  .tab-btn.active {
    background: var(--accent);
    color: #fff;
  }
  .stats-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 12px;
    padding: 14px 24px;
    background: #0e1420;
    border-bottom: 1px solid var(--border);
  }
  .stat-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 16px;
  }
  .stat-label { font-size: 12px; color: var(--muted); margin-bottom: 5px; }
  .stat-val { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .stat-sub { font-size: 11px; color: var(--muted); margin-top: 3px; }
  .val-danger { color: var(--danger); }
  .val-success { color: var(--success); }
  .val-cyan { color: var(--cyan); }
  .val-warn { color: var(--warn); }

  main {
    flex: 1;
    padding: 18px 24px;
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 20px;
    align-items: start;
  }
  main.mode-alarms-only {
    grid-template-columns: 1fr;
  }
  main.mode-alarms-only .video-section {
    display: none;
  }
  @media (max-width: 1100px) {
    main { grid-template-columns: 1fr; }
  }

  .panel-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .panel-header {
    padding: 13px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: rgba(255, 255, 255, 0.02);
  }
  .panel-title { font-size: 15px; font-weight: 600; display: flex; align-items: center; gap: 8px; }
  .badge {
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
  }
  .badge-red { background: var(--danger-bg); color: #ff6b6b; border: 1px solid rgba(239,68,68,0.35); }
  .badge-blue { background: rgba(59,130,246,0.16); color: #60a5fa; border: 1px solid rgba(59,130,246,0.35); }

  .video-wrap {
    background: #05070b;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 360px;
    position: relative;
  }
  .video-wrap img {
    width: 100%;
    height: auto;
    display: block;
    max-height: 74vh;
    object-fit: contain;
  }
  .vllm-banner {
    padding: 10px 16px;
    background: #0f172a;
    border-top: 1px solid var(--border);
    font-size: 13px;
    color: #38bdf8;
    font-family: Consolas, monospace;
  }

  .alarms-container {
    padding: 16px;
    max-height: calc(100vh - 235px);
    overflow-y: auto;
    display: grid;
    grid-template-columns: 1fr;
    gap: 14px;
  }
  main.mode-alarms-only .alarms-container {
    max-height: none;
    grid-template-columns: repeat(auto-fill, minmax(360px, 1fr));
  }
  .empty-tip {
    text-align: center;
    padding: 56px 20px;
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
  }
  .alarm-card {
    background: var(--card);
    border: 1px solid rgba(239, 68, 68, 0.35);
    border-left: 4px solid var(--danger);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: transform 0.15s, box-shadow 0.15s;
  }
  .alarm-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.4);
  }
  .alarm-thumb-wrap {
    position: relative;
    background: #090d14;
    cursor: zoom-in;
    aspect-ratio: 16 / 9;
    overflow: hidden;
  }
  .alarm-thumb-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .alarm-tag-overlay {
    position: absolute;
    top: 10px; left: 10px;
    background: rgba(220, 38, 38, 0.92);
    color: #fff;
    font-size: 12px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 6px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.45);
  }
  .alarm-time-overlay {
    position: absolute;
    bottom: 8px; right: 8px;
    background: rgba(0, 0, 0, 0.75);
    color: #f1f5f9;
    font-size: 12px;
    padding: 3px 8px;
    border-radius: 5px;
    font-variant-numeric: tabular-nums;
  }
  .alarm-body {
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .alarm-meta-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 13px;
  }
  .metrics-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }
  .pill {
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 5px;
    background: #101725;
    border: 1px solid var(--border);
    color: var(--text);
  }
  .pill-danger {
    background: var(--danger-bg);
    border-color: rgba(239, 68, 68, 0.45);
    color: #fca5a5;
    font-weight: 600;
  }
  .raw-json {
    font-family: Consolas, monospace;
    font-size: 11px;
    color: var(--muted);
    background: #0d131f;
    padding: 6px 9px;
    border-radius: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .card-actions {
    display: flex;
    gap: 8px;
    margin-top: 2px;
  }
  .btn-sm {
    flex: 1;
    text-align: center;
    text-decoration: none;
    font-size: 12px;
    padding: 6px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #111927;
    color: var(--text);
    cursor: pointer;
    transition: background 0.15s;
  }
  .btn-sm:hover { background: #223049; }

  /* 高清大图对比预览弹窗 */
  .modal-backdrop {
    display: none;
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.86);
    z-index: 1000;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-box {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    max-width: 1120px;
    width: 100%;
    max-height: 92vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .modal-top {
    padding: 12px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .modal-img-area {
    background: #05070b;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: auto;
    padding: 12px;
    max-height: 76vh;
  }
  .modal-img-area img {
    max-width: 100%;
    max-height: 72vh;
    border-radius: 6px;
  }
  .close-btn {
    background: #273449;
    color: #fff;
    border: none;
    padding: 6px 14px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
  }
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="live-dot" id="connDot"></div>
    <div>
      <h1>安全帽违规智能复核平台</h1>
      <div class="sub">RK3588 NPU (YOLOv8 25FPS 实时初筛 + 三级去重) &rarr; 登临 KS20 (Qwen3.5-35B-A3B 大模型视觉复核)</div>
    </div>
  </div>
  <div class="tab-group">
    <button class="tab-btn active" id="tabSplit" onclick="switchView('split')">实时监控 + 确认违规栏</button>
    <button class="tab-btn" id="tabAlarms" onclick="switchView('alarms')">全屏确认违规证据墙</button>
  </div>
</header>

<section class="stats-bar">
  <div class="stat-card">
    <div class="stat-label">NPU 实时帧率 / 推理耗时</div>
    <div class="stat-val val-success" id="stFps">-- FPS</div>
    <div class="stat-sub" id="stNpu">NPU 单帧耗时: -- ms</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">当前画面实时人员</div>
    <div class="stat-val" id="stCurWorkers">0 人</div>
    <div class="stat-sub" id="stCurDetail">已戴安全帽: 0 | 疑似未戴: 0</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">三级去重过滤效率</div>
    <div class="stat-val val-warn" id="stDedup">0 帧</div>
    <div class="stat-sub" id="stYoloRaw">YOLO 累计初筛告警: 0 帧</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">vLLM 已确认真实违规</div>
    <div class="stat-val val-danger" id="stConfirmed">0 起</div>
    <div class="stat-sub" id="stSubmitted">累计送检大模型: 0 次</div>
  </div>
  <div class="stat-card">
    <div class="stat-label">vLLM 成功拦截误报</div>
    <div class="stat-val val-cyan" id="stFiltered">0 次</div>
    <div class="stat-sub">自动豁免反光/非人头误检</div>
  </div>
</section>

<main id="mainGrid">
  <section class="panel-box video-section">
    <div class="panel-header">
      <div class="panel-title">大华摄像头实时跟踪画面 <span class="badge badge-blue">25 FPS 低延迟直连</span></div>
      <span style="font-size:12px;color:var(--muted)" id="stFrames">累计检测: 0 帧</span>
    </div>
    <div class="video-wrap">
      <img id="liveStreamImg" src="/stream" alt="正在连接实时监控视频流...">
    </div>
    <div class="vllm-banner" id="stBanner">正在同步 KS20 vLLM 复核引擎状态...</div>
  </section>

  <section class="panel-box">
    <div class="panel-header">
      <div class="panel-title">
        vLLM 确认违规抓拍记录
        <span class="badge badge-red" id="alarmCountBadge">0 条记录</span>
      </div>
      <button class="btn-sm" style="flex:none;padding:5px 12px" onclick="fetchAlarms(true)">刷新列表</button>
    </div>
    <div class="alarms-container" id="alarmsList">
      <div class="empty-tip">正在加载已确认的违规抓拍记录...</div>
    </div>
  </section>
</main>

<div class="modal-backdrop" id="imgModal" onclick="if(event.target===this)closeModal()">
  <div class="modal-box">
    <div class="modal-top">
      <div id="modalTitle" style="font-weight:600;font-size:14px">违规证据详情</div>
      <div style="display:flex;gap:8px">
        <button class="btn-sm" id="btnShowScene" onclick="setModalImg('scene')">查看现场全景画框图</button>
        <button class="btn-sm" id="btnShowCrop" onclick="setModalImg('crop')">查看送检 vLLM 高清局部原图</button>
        <button class="close-btn" onclick="closeModal()">关闭 (ESC)</button>
      </div>
    </div>
    <div class="modal-img-area">
      <img id="modalImg" src="" alt="证据大图">
    </div>
  </div>
</div>

<script>
let lastAlarmCount = -1;
let lastFirstFile = "";
let curModalScene = "";
let curModalCrop = "";

function switchView(mode) {
  const mainEl = document.getElementById('mainGrid');
  const streamImg = document.getElementById('liveStreamImg');
  document.getElementById('tabSplit').classList.toggle('active', mode === 'split');
  document.getElementById('tabAlarms').classList.toggle('active', mode === 'alarms');
  if (mode === 'alarms') {
    mainEl.classList.add('mode-alarms-only');
    streamImg.src = '';
  } else {
    mainEl.classList.remove('mode-alarms-only');
    streamImg.src = '/stream?t=' + Date.now();
  }
}

function openModal(title, sceneUrl, cropUrl, initialType) {
  curModalScene = sceneUrl;
  curModalCrop = cropUrl;
  document.getElementById('modalTitle').textContent = title;
  document.getElementById('btnShowCrop').style.display = cropUrl ? 'inline-block' : 'none';
  setModalImg(initialType || 'scene');
  document.getElementById('imgModal').classList.add('open');
}

function setModalImg(type) {
  const url = (type === 'crop' && curModalCrop) ? curModalCrop : curModalScene;
  document.getElementById('modalImg').src = url;
  document.getElementById('btnShowScene').style.borderColor = (type === 'scene') ? '#3b82f6' : '#28354d';
  document.getElementById('btnShowCrop').style.borderColor = (type === 'crop') ? '#3b82f6' : '#28354d';
}

function closeModal() {
  document.getElementById('imgModal').classList.remove('open');
}
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeModal(); });

function escapeHtml(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function fetchAlarms(forceRender) {
  try {
    const r = await fetch('/api/alarms', {cache: 'no-store'});
    if (!r.ok) return;
    const list = await r.json();
    const firstFile = list.length > 0 ? list[0].scene_file : "";
    if (!forceRender && list.length === lastAlarmCount && firstFile === lastFirstFile) {
      return;
    }
    lastAlarmCount = list.length;
    lastFirstFile = firstFile;

    document.getElementById('alarmCountBadge').textContent = list.length + ' 条记录';
    const box = document.getElementById('alarmsList');
    if (list.length === 0) {
      box.innerHTML = '<div class="empty-tip">暂无经 vLLM 确认的未戴安全帽违规记录。<br>当镜头前出现未戴安全帽人员并经大模型复核确认后，现场抓拍证据将实时自动展示在此处。</div>';
      return;
    }

    box.innerHTML = list.map(item => {
      const sceneUrl = '/evidence/' + encodeURIComponent(item.scene_file);
      const cropUrl = item.crop_file ? ('/evidence/' + encodeURIComponent(item.crop_file)) : '';
      const title = '事件 #' + item.event_id + ' | 人员 Track #' + item.track_id + ' | ' + item.time_str;
      return `
        <article class="alarm-card">
          <div class="alarm-thumb-wrap" onclick="openModal('${escapeHtml(title)}', '${sceneUrl}', '${cropUrl}', 'scene')">
            <img src="${sceneUrl}" loading="lazy" alt="违规现场抓拍">
            <span class="alarm-tag-overlay">vLLM 确认未戴安全帽 (${item.vllm_unhatted}人)</span>
            <span class="alarm-time-overlay">${escapeHtml(item.time_str)}</span>
          </div>
          <div class="alarm-body">
            <div class="alarm-meta-row">
              <strong>人员轨迹 ID: #${item.track_id}</strong>
              <span style="color:var(--muted);font-size:12px">事件 #${item.event_id} &middot; 复核耗时 ${Number(item.latency_sec).toFixed(2)}s</span>
            </div>
            <div class="metrics-pills">
              <span class="pill pill-danger">未戴安全帽: ${item.vllm_unhatted} 人</span>
              <span class="pill">画面总人数: ${item.vllm_persons} 人</span>
              <span class="pill">规范戴帽: ${item.vllm_helmets} 人</span>
            </div>
            <div class="raw-json" title="${escapeHtml(item.raw_output)}">vLLM 输出: ${escapeHtml(item.raw_output)}</div>
            <div class="card-actions">
              <button class="btn-sm" onclick="openModal('${escapeHtml(title)}', '${sceneUrl}', '${cropUrl}', 'scene')">放大现场图</button>
              ${cropUrl ? `<button class="btn-sm" onclick="openModal('${escapeHtml(title)}', '${sceneUrl}', '${cropUrl}', 'crop')">送检高清裁剪图</button>` : ''}
              <a class="btn-sm" href="${sceneUrl}" download="${escapeHtml(item.scene_file)}">下载存证</a>
            </div>
          </div>
        </article>`;
    }).join('');
  } catch (e) {}
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    if (!r.ok) throw new Error('offline');
    const d = await r.json();
    document.getElementById('connDot').style.background = '#10b981';
    document.getElementById('stFps').textContent = d.fps.toFixed(1) + ' FPS';
    document.getElementById('stNpu').textContent = 'NPU 单帧耗时: ' + d.npu_ms.toFixed(2) + ' ms';
    document.getElementById('stCurWorkers').textContent = d.cur_workers + ' 人';
    document.getElementById('stCurDetail').textContent = `已戴安全帽: ${d.cur_helmets} | 疑似未戴: ${d.cur_unhatted}`;
    document.getElementById('stDedup').textContent = d.dedup_suppressed + ' 帧';
    document.getElementById('stYoloRaw').textContent = `YOLO 累计初筛告警: ${d.raw_yolo_alarms} 帧`;
    document.getElementById('stConfirmed').textContent = d.vllm_confirmed + ' 起';
    document.getElementById('stSubmitted').textContent = `累计送检大模型: ${d.vllm_submitted} 次`;
    document.getElementById('stFiltered').textContent = d.vllm_filtered + ' 次';
    document.getElementById('stFrames').textContent = `累计检测: ${d.processed_frames} 帧`;
    document.getElementById('stBanner').textContent = d.vllm_banner || 'vLLM Ready';
    await fetchAlarms(false);
  } catch (e) {
    document.getElementById('connDot').style.background = '#ef4444';
  }
}

fetchAlarms(true);
pollStatus();
setInterval(pollStatus, 1500);
</script>
</body>
</html>
)HTML";

}  // namespace

WebDashboardServer::WebDashboardServer(std::string evidence_dir)
    : evidence_dir_(std::move(evidence_dir)) {}

WebDashboardServer::~WebDashboardServer() {
    stop();
}

bool WebDashboardServer::start(int port, std::atomic<bool>* external_running_flag) {
    if (port <= 0) return true;
    port_ = port;
    ext_running_ = external_running_flag;

    if (!evidence_dir_.empty() && evidence_dir_ != "none") {
        fs::create_directories(evidence_dir_);
    }

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
        std::cerr << "[警告] 创建 Web 平台套接字失败。\n";
        return false;
    }

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port));

    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 ||
        ::listen(listen_fd_, 16) < 0) {
        std::cerr << "[警告] 无法绑定 Web 端口 " << port << "（可能已被占用）。\n";
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    accept_thread_ = std::thread(&WebDashboardServer::accept_loop, this);
    std::cout << "[Web监控与违规存证平台] 已启动！电脑浏览器请访问: http://169.254.147.97:" << port_ << "\n";
    return true;
}

void WebDashboardServer::stop() {
    if (!stopped_.exchange(true)) {
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        jpg_cv_.notify_all();
        if (accept_thread_.joinable()) {
            accept_thread_.join();
        }
    }
}

void WebDashboardServer::update_telemetry(const DashboardTelemetry& t) {
    std::lock_guard<std::mutex> lk(tele_mtx_);
    telemetry_ = t;
}

void WebDashboardServer::push_annotated_frame(const cv::Mat& vis_bgr) {
    if (listen_fd_ < 0 || vis_bgr.empty() || !has_stream_clients()) {
        return;
    }

    cv::Mat preview = vis_bgr;
    if (vis_bgr.cols > 1280) {
        double scale = 1280.0 / static_cast<double>(vis_bgr.cols);
        cv::resize(vis_bgr, preview, cv::Size(), scale, scale, cv::INTER_AREA);
    }

    std::vector<uchar> jpg_buf;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 78};
    if (!cv::imencode(".jpg", preview, jpg_buf, params)) {
        return;
    }

    {
        std::lock_guard<std::mutex> lk(jpg_mtx_);
        latest_jpeg_ = std::move(jpg_buf);
        ++jpg_seq_;
    }
    jpg_cv_.notify_all();
}

bool WebDashboardServer::send_all(int fd, const void* data, size_t len) {
    const char* ptr = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void WebDashboardServer::send_http_response(
    int fd,
    const char* status,
    const char* content_type,
    const void* body,
    size_t body_len,
    const char* extra_headers
) {
    char hdr[512];
    int hlen = std::snprintf(
        hdr,
        sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "%s\r\n",
        status,
        content_type,
        body_len,
        extra_headers
    );
    if (hlen > 0 && send_all(fd, hdr, static_cast<size_t>(hlen)) && body_len > 0 && body != nullptr) {
        send_all(fd, body, body_len);
    }
}

void WebDashboardServer::accept_loop() {
    while (is_running() && listen_fd_ >= 0) {
        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cfd < 0) {
            if (!is_running()) break;
            continue;
        }
        std::thread(&WebDashboardServer::handle_client, this, cfd).detach();
    }
}

void WebDashboardServer::handle_client(int cfd) {
    timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    char req_buf[2048] = {0};
    ssize_t n = ::recv(cfd, req_buf, sizeof(req_buf) - 1, 0);
    if (n <= 0) {
        ::close(cfd);
        return;
    }

    // 解析第一行: GET /path HTTP/1.1
    std::string line1(req_buf, static_cast<size_t>(n));
    size_t sp1 = line1.find(' ');
    size_t sp2 = (sp1 != std::string::npos) ? line1.find(' ', sp1 + 1) : std::string::npos;
    std::string uri = (sp1 != std::string::npos && sp2 != std::string::npos)
                          ? line1.substr(sp1 + 1, sp2 - sp1 - 1)
                          : "/";
    size_t qmark = uri.find('?');
    std::string path = (qmark != std::string::npos) ? uri.substr(0, qmark) : uri;

    if (path == "/stream") {
        // 视频长连接流：取消 5 秒读超时，设置发送超时防止僵死连接
        timeval tv_send{};
        tv_send.tv_sec = 10;
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv_send, sizeof(tv_send));
        serve_mjpeg_stream(cfd);
    } else if (path == "/api/status") {
        serve_api_status(cfd);
    } else if (path == "/api/alarms") {
        serve_api_alarms(cfd);
    } else if (path.rfind("/evidence/", 0) == 0) {
        serve_evidence_file(cfd, path.substr(10));
    } else {
        serve_index_html(cfd);
    }

    ::close(cfd);
}

void WebDashboardServer::serve_index_html(int cfd) {
    send_http_response(
        cfd,
        "200 OK",
        "text/html; charset=utf-8",
        kDashboardHtml,
        std::strlen(kDashboardHtml),
        "Cache-Control: no-cache\r\n"
    );
}

void WebDashboardServer::serve_mjpeg_stream(int cfd) {
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Cache-Control: no-cache, private\r\n"
        "Pragma: no-cache\r\n"
        "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n";
    if (!send_all(cfd, hdr, std::strlen(hdr))) {
        return;
    }

    stream_clients_.fetch_add(1, std::memory_order_relaxed);
    uint64_t sent_seq = 0;
    std::vector<uchar> local_jpg;

    while (is_running()) {
        {
            std::unique_lock<std::mutex> lk(jpg_mtx_);
            bool ok = jpg_cv_.wait_for(lk, std::chrono::milliseconds(1000), [&]() {
                return !is_running() || jpg_seq_ > sent_seq;
            });
            if (!ok) continue;
            if (!is_running()) break;
            local_jpg = latest_jpeg_;
            sent_seq = jpg_seq_;
        }

        if (local_jpg.empty()) continue;
        char part_hdr[128];
        int hlen = std::snprintf(
            part_hdr,
            sizeof(part_hdr),
            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
            local_jpg.size()
        );
        if (!send_all(cfd, part_hdr, static_cast<size_t>(hlen)) ||
            !send_all(cfd, local_jpg.data(), local_jpg.size()) ||
            !send_all(cfd, "\r\n", 2)) {
            break;
        }
    }

    stream_clients_.fetch_sub(1, std::memory_order_relaxed);
}

void WebDashboardServer::serve_api_status(int cfd) {
    DashboardTelemetry t;
    {
        std::lock_guard<std::mutex> lk(tele_mtx_);
        t = telemetry_;
    }

    std::ostringstream oss;
    oss << "{"
        << "\"fps\":" << t.fps << ","
        << "\"npu_ms\":" << t.npu_ms << ","
        << "\"cur_workers\":" << t.cur_workers << ","
        << "\"cur_helmets\":" << t.cur_helmets << ","
        << "\"cur_unhatted\":" << t.cur_unhatted << ","
        << "\"processed_frames\":" << t.processed_frames << ","
        << "\"raw_yolo_alarms\":" << t.raw_yolo_alarms << ","
        << "\"dedup_suppressed\":" << t.dedup_suppressed << ","
        << "\"vllm_submitted\":" << t.vllm_submitted << ","
        << "\"vllm_confirmed\":" << t.vllm_confirmed << ","
        << "\"vllm_filtered\":" << t.vllm_filtered << ","
        << "\"vllm_enabled\":" << (t.vllm_enabled ? "true" : "false") << ","
        << "\"vllm_banner\":\"" << json_escape_str(t.vllm_banner) << "\""
        << "}";

    std::string body = oss.str();
    send_http_response(cfd, "200 OK", "application/json; charset=utf-8", body.data(), body.size(), "Cache-Control: no-store\r\n");
}

void WebDashboardServer::serve_api_alarms(int cfd) {
    std::vector<fs::path> json_files;
    try {
        if (!evidence_dir_.empty() && fs::exists(evidence_dir_) && fs::is_directory(evidence_dir_)) {
            for (const auto& entry : fs::directory_iterator(evidence_dir_)) {
                if (entry.is_regular_file() && entry.path().extension() == ".json") {
                    json_files.push_back(entry.path());
                }
            }
        }
    } catch (...) {}

    // 按文件名倒序排列（文件名含 YYYYMMDD_HHMMSS，最新告警排最前）
    std::sort(json_files.begin(), json_files.end(), [](const fs::path& a, const fs::path& b) {
        return a.filename().string() > b.filename().string();
    });

    if (json_files.size() > 200) {
        json_files.resize(200);
    }

    std::ostringstream oss;
    oss << "[";
    bool first = true;

    for (const auto& jp : json_files) {
        std::ifstream ifs(jp);
        if (!ifs.is_open()) continue;
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (content.empty()) continue;

        std::string ts = extract_json_string_val(content, "timestamp");
        std::string scene_p = extract_json_string_val(content, "scene_image");
        std::string crop_p = extract_json_string_val(content, "crop_image");
        std::string raw_out = extract_json_string_val(content, "vllm_raw_output");

        std::string scene_file = fs::path(scene_p).filename().string();
        std::string crop_file = crop_p.empty() ? "" : fs::path(crop_p).filename().string();
        if (scene_file.empty()) continue;

        if (!first) oss << ",";
        first = false;

        oss << "{"
            << "\"timestamp\":\"" << json_escape_str(ts) << "\","
            << "\"time_str\":\"" << json_escape_str(format_timestamp_readable(ts)) << "\","
            << "\"event_id\":" << extract_json_number_raw(content, "event_id", "0") << ","
            << "\"track_id\":" << extract_json_number_raw(content, "track_id", "0") << ","
            << "\"vllm_persons\":" << extract_json_number_raw(content, "vllm_persons", "0") << ","
            << "\"vllm_helmets\":" << extract_json_number_raw(content, "vllm_helmets", "0") << ","
            << "\"vllm_unhatted\":" << extract_json_number_raw(content, "vllm_unhatted", "1") << ","
            << "\"latency_sec\":" << extract_json_number_raw(content, "vllm_latency_sec", "0") << ","
            << "\"raw_output\":\"" << json_escape_str(raw_out) << "\","
            << "\"scene_file\":\"" << json_escape_str(scene_file) << "\","
            << "\"crop_file\":\"" << json_escape_str(crop_file) << "\""
            << "}";
    }
    oss << "]";

    std::string body = oss.str();
    send_http_response(cfd, "200 OK", "application/json; charset=utf-8", body.data(), body.size(), "Cache-Control: no-store\r\n");
}

void WebDashboardServer::serve_evidence_file(int cfd, const std::string& raw_name) {
    // URL 解码简单处理（仅允许字母数字与 _ - .）
    if (!is_safe_filename(raw_name)) {
        const char* msg = "403 Forbidden";
        send_http_response(cfd, "403 Forbidden", "text/plain", msg, std::strlen(msg));
        return;
    }

    fs::path file_path = fs::path(evidence_dir_) / raw_name;
    if (!fs::exists(file_path) || !fs::is_regular_file(file_path)) {
        const char* msg = "404 Not Found";
        send_http_response(cfd, "404 Not Found", "text/plain", msg, std::strlen(msg));
        return;
    }

    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        const char* msg = "500 Read Error";
        send_http_response(cfd, "500 Internal Server Error", "text/plain", msg, std::strlen(msg));
        return;
    }

    std::streamsize sz = ifs.tellg();
    if (sz < 0) sz = 0;
    std::vector<char> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(buf.data(), sz);
    }

    std::string ext = file_path.extension().string();
    const char* ctype = (ext == ".json") ? "application/json; charset=utf-8" : "image/jpeg";
    send_http_response(
        cfd,
        "200 OK",
        ctype,
        buf.data(),
        buf.size(),
        "Cache-Control: public, max-age=86400\r\n"
    );
}

}  // namespace helmet
