#!/usr/bin/env python3
"""Pass 1 analyzer for FdAutoLevel.

Tracks background features with KLT optical flow + RANSAC affine between
consecutive sampled frames, integrates camera roll change, anchors it to the
vertical-vanishing-point roll detector at sparse keyframes, and writes a smooth
per-time correction curve CSV for the OFX plugin (Pass 2).

Usage:
  python pass1_track.py <video> <out.csv> [--fps 15] [--anchor 0.5]
"""
import argparse
import csv
import math
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_CORE = os.path.join(ROOT, "test_core.exe")


def detect_anchor(rgba_path, sw, sh):
    """Run the C++ vertical-VP detector on one frame; returns angle or None."""
    p = subprocess.run([TEST_CORE, rgba_path, str(sw), str(sh)], capture_output=True, text=True)
    line = p.stdout.strip()
    if "valid=1" not in line:
        return None
    m = re.search(r"angle=(-?\d+(?:\.\d+)?)", line)
    if not m:
        return None
    return float(m.group(1))


def detect_anchor_at(frame, width, raw_path):
    """Resize a frame to `width` and run the anchor detector."""
    h0, w0 = frame.shape[:2]
    sw = int(width)
    sh = max(12, int(round(h0 * sw / w0)))
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    rgba = np.ones((sh, sw, 4), np.float32)
    rgba[..., :3] = small.astype(np.float32)[..., ::-1] / 255.0
    rgba.tofile(raw_path)
    return detect_anchor(raw_path, sw, sh)


def gaussian_smooth(arr, sigma):
    if len(arr) < 3 or sigma <= 0:
        return np.asarray(arr, dtype=np.float64)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(np.asarray(arr, dtype=np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, k, mode="valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out_csv")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--anchor", type=float, default=0.5)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("cannot open video: " + args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0
    sample_step = max(1, int(round(fps / args.fps)))
    out_fps = fps / sample_step
    anchor_every = max(1, int(round(args.anchor * out_fps)))
    anchor_every600 = max(1, int(round(0.25 * out_fps)))
    print(f"video {os.path.basename(args.video)} {fps:.3f}fps {total_frames} frames {duration:.2f}s -> analyze {out_fps:.2f}fps")

    raw_path = os.path.join(tempfile.gettempdir(), "fd_track_anchor.raw")
    raw_path600 = os.path.join(tempfile.gettempdir(), "fd_track_anchor600.raw")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Per-sample data
    times = []
    rel = []          # integrated KLT roll relative to shot start
    anchors = []      # 360-wide anchor angle or None (fast baseline)
    anchors600 = []   # 600-wide fallback anchor for shots where 360 finds nothing
    shots = []        # shot id per sample
    shot_id = 0

    prev_gray = None
    prev_frame = None
    prev_hist = None
    cur_rel = 0.0
    frame_idx = 0
    sample_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        is_sample = (frame_idx % sample_step == 0)
        if is_sample:
            h0, w0 = frame.shape[:2]
            sw = 360
            sh = int(round(h0 * sw / w0))
            sh = max(12, sh)
            small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            hsv_small = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv_small], [0, 1], None, [30, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)

            # Shot cut detection: color-histogram change plus blurred frame
            # difference. Fast camera pans change frame difference moderately
            # but keep the histogram almost unchanged, so they are not cut.
            cut = False
            if prev_gray is not None and prev_gray.shape == gray.shape:
                bg = cv2.GaussianBlur(gray, (0, 0), 3.0)
                bp = cv2.GaussianBlur(prev_gray, (0, 0), 3.0)
                absdiff = np.mean(np.abs(bg.astype(np.float32) - bp.astype(np.float32)))
                hdist = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if (absdiff > 30.0 and hdist > 0.25) or (hdist > 0.22 and absdiff > 18.0):
                    cut = True

            # KLT background tracking
            delta_deg = 0.0
            inliers = 0
            if prev_gray is not None and not cut and prev_gray.shape == gray.shape:
                mask = np.full(gray.shape, 255, np.uint8)
                # Down-weight central lower subject area; keep borders and top.
                x1, x2 = int(sw * 0.16), int(sw * 0.84)
                y1 = int(sh * 0.32)
                mask[y1:, x1:x2] = 0
                pts0 = cv2.goodFeaturesToTrack(prev_gray, maxCorners=500, qualityLevel=0.008,
                                                minDistance=10, blockSize=7, mask=mask)
                if pts0 is not None and len(pts0) >= 20:
                    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts0, None,
                                                         winSize=(21, 21), maxLevel=3,
                                                         criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None,
                                                          winSize=(21, 21), maxLevel=3,
                                                          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                    fb = np.linalg.norm(pts0.reshape(-1, 2) - p0r.reshape(-1, 2), axis=1)
                    good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 0.8)
                    a = pts0.reshape(-1, 2)[good]
                    b = p1.reshape(-1, 2)[good]
                    if len(a) >= 12:
                        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                                             ransacReprojThreshold=1.5,
                                                             maxIters=2000, confidence=0.995)
                        if M is not None and inl is not None:
                            inliers = int(inl.sum())
                            if inliers >= 10:
                                # M = [s*cos, -s*sin, tx; s*sin, s*cos, ty]
                                delta_deg = math.degrees(math.atan2(M[1, 0], M[0, 0]))
                            # else: tracking too weak this step, hold accumulated roll

            if cut:
                shot_id += 1
                cur_rel = 0.0

            cur_rel += delta_deg

            # Sparse absolute anchor from C++ vertical vanishing point detector.
            # 360 wide is fast for long architectural lines. At 600 wide, shorter
            # vertical structures become visible, so it is used as a per-shot
            # fallback when the 360-wide pass finds no reliable cluster.
            anchor_val = None
            anchor_val600 = None
            if sample_idx % anchor_every == 0:
                rgba = np.ones((sh, sw, 4), np.float32)
                rgba[..., :3] = small.astype(np.float32)[..., ::-1] / 255.0
                rgba.tofile(raw_path)
                anchor_val = detect_anchor(raw_path, sw, sh)
            if sample_idx % anchor_every600 == 0:
                anchor_val600 = detect_anchor_at(frame, 600, raw_path600)

            times.append(frame_idx / fps)
            rel.append(cur_rel)
            anchors.append(anchor_val)
            anchors600.append(anchor_val600)
            shots.append(shot_id)

            prev_gray = gray
            prev_hist = hist
            sample_idx += 1

        frame_idx += 1

    cap.release()
    if not times:
        raise SystemExit("no frames analyzed")

    times = np.array(times, dtype=np.float64)
    rel = np.array(rel, dtype=np.float64)
    shots = np.array(shots, dtype=np.int32)
    n = len(times)
    result = np.zeros(n, dtype=np.float64)

    uniq = sorted(set(int(s) for s in shots))

    # Determine the KLT sign convention from consecutive anchor pairs in the
    # same shot: true camera roll moves the integrated KLT angle in the
    # opposite/same direction consistently over the whole video.
    d_anchor = []
    d_rel = []
    for sid in uniq:
        idxs = np.where(shots == sid)[0]
        anc_idx = [k for k in idxs if anchors[k] is not None]
        for j in range(len(anc_idx) - 1):
            k1, k2 = anc_idx[j], anc_idx[j + 1]
            dt = times[k2] - times[k1]
            if 0.2 <= dt <= 0.9:
                d_anchor.append(anchors[k2] - anchors[k1])
                d_rel.append(rel[k2] - rel[k1])
    global_sign = -1.0
    if len(d_anchor) >= 4:
        da = np.asarray(d_anchor, dtype=np.float64)
        dr = np.asarray(d_rel, dtype=np.float64)
        strong = (np.abs(da) > 0.7) | (np.abs(dr) > 0.7)
        if strong.sum() >= 3:
            da_s, dr_s = da[strong], dr[strong]
        else:
            da_s, dr_s = da, dr
        den = float(np.linalg.norm(da_s) * np.linalg.norm(dr_s))
        if den > 1e-6:
            corr = float(np.dot(da_s, dr_s) / den)
            global_sign = -1.0 if corr < 0 else 1.0
            print(f"global KLT sign={int(global_sign):+d} (delta corr={corr:+.3f}, used={len(da_s)}/{len(da)})")
        else:
            print(f"global KLT sign={int(global_sign):+d} (no roll variation, default)")
    else:
        print(f"global KLT sign={int(global_sign):+d} (too few pairs, default)")

    def shuffle_clean(vals, max_dev=2.2):
        """Reject anchors far from the shot median (false VP line families)."""
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) == 0:
            return np.zeros(0, dtype=bool)
        med = float(np.median(arr))
        keep = np.abs(arr - med) <= max_dev
        if keep.any():
            med2 = float(np.median(arr[keep]))
            keep = np.abs(arr - med2) <= max_dev
        return keep

    def build_shot(sid, anc_source, max_dev):
        idxs = np.where(shots == sid)[0]
        if len(idxs) == 0:
            return None, "EMPTY"
        t0_s, t1_s = times[idxs[0]], times[idxs[-1]]
        anc_idx = [k for k in idxs if anc_source[k] is not None]
        if len(anc_idx) < 1:
            return None, f"NO ANCHOR ({t0_s:6.2f}-{t1_s:6.2f}s)"

        a_all = np.array([anc_source[k] for k in anc_idx], dtype=np.float64)
        keep = shuffle_clean(a_all, max_dev=max_dev) & (np.abs(a_all) <= 6.0)
        clean = [(anc_idx[j], float(a_all[j])) for j in range(len(anc_idx)) if keep[j]]
        if not clean:
            return None, f"raw={len(anc_idx):3d} ALL ANCHORS REJECTED"

        # 3-tap median filter on cleaned anchor angles: removes single noisy
        # readings while preserving a linear roll ramp unchanged.
        if len(clean) >= 3:
            vals = np.array([a for _, a in clean], dtype=np.float64)
            med3 = vals.copy()
            for j in range(len(vals)):
                lo, hi = max(0, j - 1), min(len(vals), j + 2)
                med3[j] = float(np.median(vals[lo:hi]))
            clean = [(clean[j][0], float(med3[j])) for j in range(len(clean))]

        # Group cleaned anchors into supported clusters (gap <= 1.25 s).
        # A single isolated anchor is not trusted as an absolute pose.
        clusters = []
        cur = [clean[0]]
        for item in clean[1:]:
            if times[item[0]] - times[cur[-1][0]] <= 1.25:
                cur.append(item)
            else:
                clusters.append(cur)
                cur = [item]
        clusters.append(cur)
        clusters = [cl for cl in clusters if len(cl) >= 2]
        if not clusters:
            return None, f"raw={len(anc_idx):3d} clean={len(clean):3d} NO ANCHOR CLUSTER"

        shot_out = np.zeros(len(idxs), dtype=np.float64)
        for cl in clusters:
            k_first, a_first = cl[0]
            k_last, a_last = cl[-1]
            # Support window extends 1.25 s before first / after last anchor,
            # clipped to shot bounds. Beyond it we output 0 (unknown -> safe).
            support_t0 = max(t0_s, times[k_first] - 1.25)
            support_t1 = min(t1_s, times[k_last] + 1.25)
            fade_in = 0.25 if support_t0 > t0_s + 1e-6 else 0.0
            fade_out = 0.25 if support_t1 < t1_s - 1e-6 else 0.0
            for local_pos, k in enumerate(idxs):
                t = times[k]
                if t < support_t0 or t > support_t1:
                    continue
                if t <= times[k_first]:
                    base = a_first + global_sign * (rel[k] - rel[k_first])
                    base = float(np.clip(base, a_first - 1.0, a_first + 1.0))
                elif t >= times[k_last]:
                    base = a_last + global_sign * (rel[k] - rel[k_last])
                    base = float(np.clip(base, a_last - 1.0, a_last + 1.0))
                else:
                    seg = 0
                    while seg + 1 < len(cl) and times[cl[seg + 1][0]] < t:
                        seg += 1
                    (ki, ai), (kj, aj) = cl[seg], cl[seg + 1]
                    dt = max(1e-6, times[kj] - times[ki])
                    u = float((t - times[ki]) / dt)
                    lin = ai + (aj - ai) * u
                    pred = ai + global_sign * (rel[k] - rel[ki])
                    dev = float(np.clip(pred - lin, -0.6, 0.6))
                    base = lin + dev * math.sin(math.pi * u)
                # Fade only at internal cluster edges; at shot boundaries the
                # correction is active immediately (no forced ramp from zero).
                edges = []
                if fade_in > 0:
                    edges.append(t - support_t0)
                if fade_out > 0:
                    edges.append(support_t1 - t)
                if edges:
                    edge_d = min(edges)
                    w = float(np.clip(edge_d / 0.25, 0.0, 1.0))
                    w = w * w * (3.0 - 2.0 * w)
                else:
                    w = 1.0
                shot_out[local_pos] = base * w

        shot_out = np.clip(shot_out, -12.0, 12.0)
        msg = (f"raw={len(anc_idx):3d} clean={len(clean):3d} "
               f"clusters={len(clusters)} range=({shot_out.min():+.2f},{shot_out.max():+.2f})")
        return shot_out, msg

    for sid in uniq:
        idxs = np.where(shots == sid)[0]
        if len(idxs) == 0:
            continue
        t0_s, t1_s = times[idxs[0]], times[idxs[-1]]
        shot_out, msg = build_shot(sid, anchors, 2.2)
        used_res = "360"
        if shot_out is None:
            shot_out, msg600 = build_shot(sid, anchors600, 2.5)
            if shot_out is not None:
                msg = msg600
                used_res = "600"
            else:
                msg = f"{msg}; {msg600}"
        if shot_out is None:
            print(f"shot {sid:02d} {t0_s:6.2f}-{t1_s:6.2f}s : {msg} -> 0 deg")
            continue

        shot_out = gaussian_smooth(shot_out, max(0.6, 0.16 * out_fps))
        shot_out[np.abs(shot_out) < 0.10] = 0.0
        result[idxs] = shot_out
        print(f"shot {sid:02d} {t0_s:6.2f}-{t1_s:6.2f}s [{used_res}] : {msg}")

    # Write CSV
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_sec", "angle_deg"])
        for t, a in zip(times, result):
            w.writerow([f"{t:.4f}", f"{a:.4f}"])
    print(f"wrote {args.out_csv}  samples={n}  angle range=({result.min():+.2f},{result.max():+.2f})")


if __name__ == "__main__":
    main()