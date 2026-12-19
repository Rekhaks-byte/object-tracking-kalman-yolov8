import os
import time
import tempfile
import subprocess
import collections

import cv2
import numpy as np
import yaml
import streamlit as st
import matplotlib.pyplot as plt
import imageio_ffmpeg
from ultralytics import YOLO

from kalman_filter import KalmanCV

KEEP = [0, 1, 2, 3, 5, 7]

st.set_page_config(page_title="Tracking demo", layout="wide")
st.title("Object Detection and Tracking with a Kalman Filter")
st.caption("YOLOv8n (pretrained) + ByteTrack + my own Kalman filter in NumPy.")


def kf_track(frames, pts, q=0.3, r=16.0):
    kf = KalmanCV(pts[0][0], pts[0][1], q, r)
    fr = [frames[0]]
    sm = [pts[0].copy()]
    flag = [0]
    for i in range(1, len(frames)):
        n_missed = frames[i] - frames[i - 1] - 1
        for g in range(n_missed):
            fr.append(frames[i - 1] + 1 + g)
            sm.append(kf.predict())
            flag.append(1)
        kf.predict()
        fr.append(frames[i])
        sm.append(kf.update(pts[i]))
        flag.append(0)
    return np.array(fr), np.array(sm), np.array(flag)


def jitter(p):
    d2 = np.diff(p, 2, axis=0)
    return np.linalg.norm(d2, axis=1).mean()


def track_video(path, high_thresh, buffer, max_frames, width, progress):
    new_thresh = high_thresh + 0.1
    if new_thresh != max(new_thresh, 0.4):
        new_thresh = 0.4
    cfg = {}
    cfg["tracker_type"] = "bytetrack"
    cfg["track_high_thresh"] = high_thresh
    cfg["track_low_thresh"] = 0.1
    cfg["new_track_thresh"] = new_thresh
    cfg["track_buffer"] = buffer
    cfg["match_thresh"] = 0.8
    cfg["fuse_score"] = True
    cfg_path = os.path.join(tempfile.gettempdir(), "bytetrack_app.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    total = min(total, max_frames)
    scale = min(1.0, width / W0)
    W = int(W0 * scale) // 2 * 2
    H = int(H0 * scale) // 2 * 2

    raw_path = os.path.join(tempfile.gettempdir(), "app_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(raw_path, fourcc, fps_in, (W, H))
    tracks = collections.defaultdict(list)
    trails = collections.defaultdict(list)
    times = []
    fi = 0
    


def track_video(path, high_thresh, buffer, max_frames, width, progress):
    new_thresh = high_thresh + 0.1
    if new_thresh != max(new_thresh, 0.4):
        new_thresh = 0.4
    cfg = {}
    cfg["tracker_type"] = "bytetrack"
    cfg["track_high_thresh"] = high_thresh
    cfg["track_low_thresh"] = 0.1
    cfg["new_track_thresh"] = new_thresh
    cfg["track_buffer"] = buffer
    cfg["match_thresh"] = 0.8
    cfg["fuse_score"] = True
    cfg_path = os.path.join(tempfile.gettempdir(), "bytetrack_app.yaml")
    with open(cfg_path, "w") as f:
        yaml.safe_dump(cfg, f)

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(path)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames
    total = min(total, max_frames)
    scale = min(1.0, width / W0)
    W = int(W0 * scale) // 2 * 2
    H = int(H0 * scale) // 2 * 2

    raw_path = os.path.join(tempfile.gettempdir(), "app_raw.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    wr = cv2.VideoWriter(raw_path, fourcc, fps_in, (W, H))
    tracks = collections.defaultdict(list)
    trails = collections.defaultdict(list)
    times = []
    fi = 0
    while fi != max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (W, H))
        t0 = time.perf_counter()
        r = model.track(frame, persist=True, tracker=cfg_path, conf=0.1,
                        classes=KEEP, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        if r.boxes.id is not None:
            ids = r.boxes.id.int().cpu().tolist()
            boxes = r.boxes.xyxy.cpu().numpy()
            clss = r.boxes.cls.int().cpu().tolist()
            for tid, b, c in zip(ids, boxes, clss):
                x1, y1, x2, y2 = b
                tracks[tid].append((fi, x1, y1, x2, y2))
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                trails[tid].append((cx, cy))
                col = ((tid * 37) % 255, (tid * 91) % 255, (tid * 53) % 255)
                p1 = (int(x1), int(y1))
                p2 = (int(x2), int(y2))
                cv2.rectangle(frame, p1, p2, col, 2)
                label = "ID " + str(tid) + " " + model.names[c]
                cv2.putText(frame, label, (p1[0], max(p1[1] - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
                pts = np.array(trails[tid][-30:], dtype=np.int32)
                cv2.polylines(frame, [pts], False, col, 2)
        wr.write(frame)
        fi += 1
        msg = "Frame " + str(fi) + " of " + str(total)
        progress.progress(min(fi / max(total, 1), 1.0), text=msg)
    cap.release()
    wr.release()

    out_path = os.path.join(tempfile.gettempdir(), "app_out.mp4")
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error", "-i", raw_path,
           "-vcodec", "libx264", "-pix_fmt", "yuv420p", out_path]
    subprocess.run(cmd, check=True)
    return out_path, tracks, times, fi


def analyse(tracks, times, fi):
    res = {}
    for tid, v in tracks.items():
        if len(v) > 29:
            a = np.array(v, dtype=float)
            cx = (a[:, 1] + a[:, 3]) / 2
            cy = (a[:, 2] + a[:, 4]) / 2
            pts = np.stack([cx, cy], axis=1)
            fr = a[:, 0].astype(int)
            sfr, sm, flag = kf_track(fr, pts)
            res[tid] = (fr, pts, sm, flag)

    lengths = np.array([len(v) for v in tracks.values()] or [0])
    gap_free = [v for v in res.values() if v[3].sum() == 0 and len(v[1]) > 5]
    jr = [jitter(v[1]) for v in gap_free]
    js = [jitter(v[2]) for v in gap_free]
    gaps = []
    for v in res.values():
        for g in np.diff(v[0]) - 1:
            if g > 0:
                gaps.append(int(g))
    gaps = np.array(gaps, dtype=int)
    short = int(np.isin(gaps, [1, 2, 3, 4, 5]).sum())
    fps = float("nan")
    if len(times) > 6:
        fps = float(1 / np.mean(times[5:]))

    stats = {}
    stats["ids"] = len(tracks)
    stats["avg_len"] = float(lengths.mean())
    stats["short_ids"] = int(np.less(lengths, 10).sum())
    stats["fps"] = fps
    stats["stable"] = len(res)
    stats["jit_n"] = len(jr)
    stats["jit_raw"] = float(np.mean(jr)) if jr else float("nan")
    stats["jit_smooth"] = float(np.mean(js)) if js else float("nan")
    stats["gaps"] = len(gaps)
    stats["gaps_short"] = short
    return stats, res


with st.sidebar:
    st.header("Settings")
    high = st.slider("Detection confidence", 0.2, 0.6, 0.3, 0.05)
    buffer = st.slider("Track buffer (frames)", 10, 90, 60, 10)
    max_frames = st.slider("Max frames to process", 60, 300, 150, 30)
    width = st.select_slider("Resize width (px)", options=[480, 640, 960], value=640)

up = st.file_uploader("Upload a short traffic video (mp4)", type=["mp4", "mov", "avi"])

if up is not None and st.button("Run pipeline", type="primary"):
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(up.read())
    tmp.close()
    bar = st.progress(0.0, text="Starting")
    out_path, tracks, times, fi = track_video(tmp.name, high, buffer, max_frames, width, bar)
    stats, res = analyse(tracks, times, fi)
    bar.empty()
    st.session_state["result"] = (out_path, stats, res)

if "result" in st.session_state:
    out_path, s, res = st.session_state["result"]
    st.subheader("Tracked video")
    st.video(out_path)

    st.subheader("Tracking results")
    c = st.columns(4)
    c[0].metric("Unique track IDs", s["ids"])
    c[1].metric("Avg track length", str(round(s["avg_len"], 1)) + " frames")
    c[2].metric("IDs under 10 frames", s["short_ids"])
    c[3].metric("Detect + track FPS", str(round(s["fps"], 1)))
    st.caption("Unique IDs is not the number of vehicles. One car often gets several IDs.")

    st.subheader("Kalman filter results")
    k = st.columns(3)
    k[0].metric("Stable tracks (30+ frames)", s["stable"])
    if s["jit_n"] > 0:
        pct = (1 - s["jit_smooth"] / s["jit_raw"]) * 100
        txt = str(round(s["jit_raw"], 2)) + " to " + str(round(s["jit_smooth"], 2)) + " px"
        title = "Jitter (n=" + str(s["jit_n"]) + " tracks)"
        k[1].metric(title, txt, str(round(pct)) + "% lower")
    else:
        k[1].metric("Jitter", "no gap-free tracks")
    k[2].metric("Detector gaps of 1-5 frames", str(s["gaps_short"]) + " of " + str(s["gaps"]))

    if res:
        order = sorted(res, key=lambda t: -len(res[t][0]))
        tid = st.selectbox("Pick a track to plot", order)
        fr, pts, sm, flag = res[tid]
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(pts[:, 0], pts[:, 1], ".-", color="gray", alpha=0.6, label="raw (detector)")
        ax.plot(sm[:, 0], sm[:, 1], "-", color="tab:blue", lw=2, label="Kalman smoothed")
        if flag.sum() > 0:
            ax.scatter(sm[flag == 1, 0], sm[flag == 1, 1], color="red", s=30,
                       zorder=5, label="predicted (missed)")
        ax.invert_yaxis()
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        ax.set_title("Track ID " + str(tid))
        ax.legend(fontsize=8)
        st.pyplot(fig)
        st.caption("Over long gaps (16+ frames) the prediction drifts from the true path.")
    else:
        st.info("No track reached 30 detections. Try more frames.")

st.divider()
st.caption("Pretrained YOLOv8n (COCO). On my clip, Kalman prediction was not better than holding the last position. Smoothing reduced jitter.")
