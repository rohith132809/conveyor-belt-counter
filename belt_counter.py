"""
belt_counter.py - real-time object count, per-object speed and belt speed from ONE fixed camera.

Pipeline (all classical CV, no GPU, runs faster than real time on a laptop CPU):
 1. Calibration: 4 clicked/known belt corners -> homography -> top-down ("plan view") image in metres.
 2. Belt speed: phase correlation of the belt texture between consecutive plan-view frames,
    with objects masked out. Independent of objects, so it works with an empty belt, and it
    reads ~0 when the belt stops.
 3. Detection: objects = pixels that differ from the belt's own colour (per-column median of the
    current frame -> adapts to lighting changes / shadows). Touching objects are split along
    their dark seam lines.
 4. Tracking: every object rides the belt, so each track is PREDICTED to move by the measured belt
    shift every frame. Hungarian matching against detections. If blobs merge, tracks keep
    coasting with the belt instead of being lost, and no duplicate track is created.
 5. Count: an object is counted once when its centre crosses the counting line (hysteresis, ID-based).
 6. Object speed: least-squares slope of its position over the last ~0.8 s of real detections.
"""
import argparse, csv, json, time
from collections import deque
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


# ----------------------------------------------------------------------------- calibration
class Calib:
    def __init__(self, path):
        c = json.load(open(path))
        self.ppm, self.line_m = c["ppm"], c["line_m"]
        self.W, self.H = int(c["length_m"] * self.ppm), int(c["width_m"] * self.ppm)
        dst = np.float32([[0, 0], [self.W, 0], [self.W, self.H], [0, self.H]])
        self.H_c2r = cv2.getPerspectiveTransform(np.float32(c["image_points"]), dst)
        self.H_r2c = np.linalg.inv(self.H_c2r)
        self.line_px = self.line_m * self.ppm

    def to_cam(self, pts):
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), self.H_r2c).reshape(-1, 2)


def click_calibration(video, length_m, width_m, ppm, line_m, out):
    """Interactive: click TL, TR, BR, BL of the belt area (TL->TR is the travel direction)."""
    cap = cv2.VideoCapture(video)
    ok, f = cap.read()
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y]); cv2.circle(f, (x, y), 5, (0, 255, 0), -1)

    cv2.namedWindow("calib"); cv2.setMouseCallback("calib", cb)
    while len(pts) < 4:
        cv2.imshow("calib", f)
        if cv2.waitKey(30) == 27: return
    json.dump(dict(image_points=pts, length_m=length_m, width_m=width_m, ppm=ppm, line_m=line_m),
              open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- belt speed
class BeltSpeed:
    def __init__(self, W, H, ppm):
        self.win = cv2.createHanningWindow((W, H), cv2.CV_32F)
        self.ppm, self.prev, self.buf = ppm, None, deque(maxlen=5)
        self.dx_px, self.speed, self.conf = 0.0, 0.0, 0.0

    def update(self, gray, fg, dt):
        g = gray.astype(np.float32)
        g -= cv2.GaussianBlur(g, (0, 0), 6)                       # high-pass: removes lighting
        valid = cv2.dilate(fg, np.ones((9, 9), np.uint8)) == 0     # ignore objects
        frac = valid.mean()
        if frac > 0.2:
            g = g / (g[valid].std() + 1e-3) * valid
        else:
            g = None
        if g is not None and self.prev is not None and dt > 0:
            (dx, dy), resp = cv2.phaseCorrelate(g, self.prev, self.win)   # +dx = belt moving right
            self.conf = resp
            # weak peaks are unreliable (can lock on a mirrored peak) -> ignore them and hold the last value
            if resp > 0.25 and abs(dx) < 80:
                self.buf.append(dx)
            dx = float(np.median(self.buf)) if self.buf else 0.0
            self.dx_px = dx
            self.speed = dx / self.ppm / dt
            if abs(self.speed) < 0.02: self.speed = 0.0
        self.prev = g if g is not None else self.prev


# ----------------------------------------------------------------------------- detection
class Detector:
    MIN_AREA = 500

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.k_open = np.ones((3, 3), np.uint8)
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.k_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self.k_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    def belt_model(self, lab):
        """Belt colour per column, estimated ONLY from belt-like pixels (so objects covering more than
        half of a column cannot corrupt it), then refined once. Tracks shadows and brightness changes.
        Computed on a coarse copy (every 4th row, every 2nd column) and upsampled: 4x cheaper."""
        sub = lab[::4, ::2]
        model = np.median(sub.reshape(-1, 3), axis=0)[None, None, :]          # global belt colour
        for _ in range(2):
            e = sub - model
            e[..., 0] *= 0.5
            cand = (np.einsum("ijk,ijk->ij", e, e) < 196.0).astype(np.float32)   # distance < 14
            s_ = cv2.blur((sub * cand[..., None]).sum(0)[None], (21, 1))[0]
            n_ = cv2.blur(cand.sum(0)[None], (21, 1))[0]
            col = np.where(n_[:, None] > 0.25, s_ / np.maximum(n_[:, None], 1e-3), model[0])
            model = col[None]
        return cv2.resize(col[None], (lab.shape[1], 1), interpolation=cv2.INTER_LINEAR)[0]

    def fill_holes(self, m, lab):
        """An object can contain belt-coloured parts (tape, label, reflection) that cut it in two.
        Narrow gaps are filled only if the foreground around them is ONE colour (same object);
        gaps between differently coloured objects stay open so they can still be told apart."""
        gap = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_fill) & (1 - m)
        n, lb, st, _ = cv2.connectedComponentsWithStats(gap, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 20: continue
            x0, y0, x1, y1 = max(x - 4, 0), max(y - 4, 0), x + w + 4, y + h + 4
            hole = (lb[y0:y1, x0:x1] == i).astype(np.uint8)
            ring = cv2.dilate(hole, np.ones((5, 5), np.uint8)) & m[y0:y1, x0:x1] & (1 - hole)
            if ring.sum() < 30: continue
            px = lab[y0:y1, x0:x1][ring > 0]
            if px.std(axis=0).max() < 14: m[y0:y1, x0:x1] |= hole
        return m

    def mask(self, rect):
        lab8 = cv2.cvtColor(cv2.GaussianBlur(rect, (5, 5), 0), cv2.COLOR_BGR2LAB)
        lab = lab8.astype(np.float32)
        med = self.belt_model(lab)
        diff = lab - med[None]
        diff[..., 0] *= 0.5                                        # lightness counts half
        d2 = np.einsum("ijk,ijk->ij", diff, diff)                  # squared distance, no sqrt needed
        thr2 = max(144.0, 16.0 * float(np.median(d2[::4, ::4])))   # = max(12, 4*median(d))^2
        m = (d2 > thr2).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_close)
        m = self.fill_holes(m, lab)
        seam = (cv2.morphologyEx(lab8[..., 0].copy(), cv2.MORPH_BLACKHAT, self.k_bh) > 12).astype(np.uint8)
        return m, seam

    def split(self, comp, seam):
        """Marker-based split of a blob: remove dark seams, erode so thin contact zones break, keep the
        cores (>= 150 px) as markers, give every blob pixel to its nearest core. None if it is one object."""
        core = cv2.erode(comp & (1 - seam), self.k_core)
        k, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=4)
        good = [j for j in range(1, k) if st[j][4] >= 150]
        if len(good) < 2: return None
        markers = np.isin(lab, good)
        _, near = cv2.distanceTransformWithLabels((~markers).astype(np.uint8), cv2.DIST_L2, 3,
                                                  labelType=cv2.DIST_LABEL_CCOMP)
        out = []
        for j in good:
            lj = np.unique(near[lab == j])[0]
            pm = ((near == lj) & (comp > 0)).astype(np.uint8)
            if pm.sum() >= self.MIN_AREA: out.append((pm, 0, 0, int(pm.sum())))
        return out if len(out) >= 2 else None

    def detect(self, mask, seam):
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        dets = []
        cut_seam = cv2.dilate(seam, np.ones((3, 3), np.uint8))
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < self.MIN_AREA: continue
            comp = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            pieces = [(comp, x, y, a)]
            if a > 2.2 * self.MIN_AREA:                            # touching objects? try to split
                sp = self.split(comp, cut_seam[y:y + h, x:x + w])
                if sp: pieces = [(pm, x, y, pa) for pm, _, _, pa in sp]
            for pm, ox, oy, pa in pieces:
                M = cv2.moments(pm, True)
                if M["m00"] == 0: continue
                ys, xs = np.nonzero(pm)
                x0, x1, y0, y1 = xs.min() + ox, xs.max() + ox + 1, ys.min() + oy, ys.max() + oy + 1
                dets.append(dict(cx=M["m10"] / M["m00"] + ox, cy=M["m01"] / M["m00"] + oy, w=x1 - x0,
                                 h=y1 - y0, area=pa, x0=x0, x1=x1, y0=y0, y1=y1,
                                 edge=(x0 <= 1 or x1 >= self.W - 2)))
        return dets


# ----------------------------------------------------------------------------- tracking
class Track:
    _n = 0

    def __init__(self, d, t):
        Track._n += 1
        self.id = Track._n
        self.cx, self.cy, self.w, self.h, self.area = d["cx"], d["cy"], d["w"], d["h"], d["area"]
        self.full = not d["edge"]          # fully inside the ROI -> size is reliable
        self.hits, self.misses = 1, 0
        self.hist = deque(maxlen=60)       # (t, cx) of real, clean detections
        self.counted, self.side, self.speed, self.born = False, None, None, t
        self.coasting = False
        self.age = 0

    @property
    def confirmed(self): return self.hits >= 3 or self.age >= 5   # coasting inside a merged blob still counts

    def box(self, infl=0):
        return (int(self.cx - self.w / 2 - infl), int(self.cy - self.h / 2 - infl),
                int(self.cx + self.w / 2 + infl), int(self.cy + self.h / 2 + infl))


class Tracker:
    GATE = 26        # px (~6.5 cm) between predicted and detected centre
    MAX_OBJ_M = 0.30 # largest plausible single object (m): stops two touching objects being fused

    def __init__(self, W, H, line_px, ppm):
        self.W, self.H, self.line, self.ppm = W, H, line_px, ppm
        self.tracks, self.count, self.events = [], 0, []

    def step(self, dets, mask, dx_px, t):
        for tr in self.tracks:                                     # predict: ride with the belt
            tr.cx += dx_px
            tr.coasting = True
            tr.age += 1
        # ---- associate
        if self.tracks and dets:
            C = np.full((len(self.tracks), len(dets)), 1e6)
            for i, tr in enumerate(self.tracks):
                for j, d in enumerate(dets):
                    dist = np.hypot(tr.cx - d["cx"], tr.cy - d["cy"])
                    if dist <= self.GATE:
                        pen = abs(np.log(d["area"] / tr.area)) if tr.full and not d["edge"] else 0
                        C[i, j] = dist + 8 * pen
            for i, j in zip(*linear_sum_assignment(C)):
                if C[i, j] < 1e5: self._update(self.tracks[i], dets[j], t)
        # ---- unmatched tracks: occluded/merged (keep coasting) or really gone
        for tr in list(self.tracks):
            if tr.coasting:
                x0, y0, x1, y1 = tr.box()
                x0, y0 = max(x0, 0), max(y0, 0)
                roi = mask[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
                if roi.size and roi.mean() > 0.5: tr.misses = 0
                else: tr.misses += 1
        # ---- new objects = foreground not explained by any existing track
        cov = np.zeros_like(mask)
        for tr in self.tracks:
            x0, y0, x1, y1 = tr.box(5)
            cv2.rectangle(cov, (x0, y0), (x1, y1), 1, -1)
        res = cv2.morphologyEx(mask & (1 - cov), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(res, connectivity=8)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 700 or w < 14 or h < 14: continue
            host = next((tr for tr in self.tracks if not tr.full and self._near(tr, x, y, w, h)), None)
            edge = x <= 1 or x + w >= self.W - 2
            if host is not None:                                   # entering object growing from border
                x0, y0, x1, y1 = host.box()
                x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x + w), max(y1, y + h)
                if (x1 - x0) > self.MAX_OBJ_M * self.ppm or (y1 - y0) > self.MAX_OBJ_M * self.ppm:
                    self.tracks.append(Track(dict(cx=cen[i][0], cy=cen[i][1], w=w, h=h, area=a, edge=edge), t))
                    continue
                host.cx, host.cy, host.w, host.h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
                host.area = host.w * host.h; host.full = not edge
                host.misses = 0
            else:
                self.tracks.append(Track(dict(cx=cen[i][0], cy=cen[i][1], w=w, h=h, area=a, edge=edge), t))
        # ---- housekeeping, counting, speed
        keep = []
        for tr in self.tracks:
            gone = (tr.misses > 6 or (not tr.confirmed and tr.misses > 0)
                    or tr.cx - tr.w / 2 > self.W + 10 or tr.cx + tr.w / 2 < -40)
            if gone: continue
            keep.append(tr)
            if tr.confirmed: self._count(tr, t)
            tr.speed = self._speed(tr, t)
        self.tracks = keep

    @staticmethod
    def _near(tr, x, y, w, h):
        x0, y0, x1, y1 = tr.box(6)
        return not (x + w < x0 or x > x1 or y + h < y0 or y > y1)

    def _update(self, tr, d, t):
        tr.coasting = False
        tr.hits += 1
        tr.misses = 0
        ratio = d["area"] / tr.area
        if not tr.full:                                            # still entering: follow the visible part
            tr.cx, tr.cy, tr.w, tr.h, tr.area = d["cx"], d["cy"], d["w"], d["h"], d["area"]
            if not d["edge"]: tr.full = True
        elif d["edge"]:                                            # leaving: centroid biased, coast
            tr.coasting = True
        elif 0.6 < ratio < 1.6:                                    # clean detection
            tr.cx, tr.cy = d["cx"], d["cy"]
            tr.w, tr.h, tr.area = [0.8 * a + 0.2 * b for a, b in
                                   ((tr.w, d["w"]), (tr.h, d["h"]), (tr.area, d["area"]))]
            tr.hist.append((t, tr.cx))
        else:                                                      # merged blob: do not trust it
            tr.coasting = True

    def _count(self, tr, t):
        hys = 6
        side = tr.side
        if tr.cx > self.line + hys: side = 1
        elif tr.cx < self.line - hys: side = -1
        if tr.side is None:
            tr.side = side
            return
        if tr.side == -1 and side == 1 and not tr.counted:
            self.count += 1; tr.counted = True
            self.events.append(dict(id=tr.id, t=round(t, 3), speed=tr.speed, n=self.count))
        elif tr.side == 1 and side == -1 and tr.counted:           # belt ran backwards
            self.count -= 1; tr.counted = False
        tr.side = side

    def _speed(self, tr, t):
        pts = [(a, b) for a, b in tr.hist if a >= t - 0.8]
        if len(pts) < 8: return None
        a, b = np.array(pts).T
        return float(np.polyfit(a - a[0], b, 1)[0] / self.ppm)


# ----------------------------------------------------------------------------- main loop
def draw(frame, cal, tr_list, count, belt_v, fps_proc, t):
    roi = cal.to_cam([[0, 0], [cal.W, 0], [cal.W, cal.H], [0, cal.H]]).astype(np.int32)
    cv2.polylines(frame, [roi], True, (255, 200, 0), 1, cv2.LINE_AA)
    ln = cal.to_cam([[cal.line_px, 0], [cal.line_px, cal.H]]).astype(np.int32)
    cv2.line(frame, tuple(ln[0]), tuple(ln[1]), (0, 0, 255), 2, cv2.LINE_AA)
    for tr in tr_list:
        if not tr.confirmed: continue
        x0, y0, x1, y1 = tr.box()
        box = cal.to_cam([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).astype(np.int32)
        col = (0, 255, 0) if tr.counted else (0, 200, 255)
        cv2.polylines(frame, [box], True, col, 2, cv2.LINE_AA)
        s = f"#{tr.id} {tr.speed:.2f} m/s" if tr.speed is not None else f"#{tr.id} ~{belt_v:.2f}"
        cv2.putText(frame, s, (int(box[:, 0].min()), int(box[:, 1].min()) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, s, (int(box[:, 0].min()), int(box[:, 1].min()) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, frame.shape[0] - 64), (360, frame.shape[0]), (0, 0, 0), -1)
    cv2.putText(frame, f"COUNT: {count}", (12, frame.shape[0] - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    state = "STOPPED" if abs(belt_v) < 0.02 else f"{belt_v:.2f} m/s"
    cv2.putText(frame, f"BELT: {state}", (12, frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if state == "STOPPED" else (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"proc {fps_proc:.0f} fps", (frame.shape[1] - 130, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)


def run(a):
    cal = Calib(a.calib)
    cap = cv2.VideoCapture(a.source)
    live = isinstance(a.source, str) and a.source.startswith(("rtsp", "http"))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    det, bs = Detector(cal.W, cal.H), BeltSpeed(cal.W, cal.H, cal.ppm)
    trk = Tracker(cal.W, cal.H, cal.line_px, cal.ppm)
    writer, log, i, t_prev, proc = None, [], 0, None, deque(maxlen=30)
    while True:
        ok, frame = cap.read()
        if not ok: break
        t0 = time.perf_counter()
        t = time.monotonic() if live else i / src_fps          # real timestamps -> robust to dropped frames
        dt = (t - t_prev) if t_prev is not None else 1 / src_fps
        rect = cv2.warpPerspective(frame, cal.H_c2r, (cal.W, cal.H))
        mask, seam = det.mask(rect)
        bs.update(cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY), mask, dt)
        dets = det.detect(mask, seam)
        trk.step(dets, mask, bs.dx_px, t)
        proc.append(time.perf_counter() - t0)
        fps_p = 1 / (np.mean(proc) + 1e-9)
        log.append((i, round(t, 3), trk.count, round(bs.speed, 4)))
        if a.out or a.show:
            draw(frame, cal, trk.tracks, trk.count, bs.speed, fps_p, t)
            if a.out:
                if writer is None:
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, frame.shape[1::-1])
                writer.write(frame)
            if a.show:
                cv2.imshow("belt", frame)
                if cv2.waitKey(1) == 27: break
        t_prev, i = t, i + 1
    if writer: writer.release()
    with open(a.log, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "t", "count", "belt_speed_mps"]); w.writerows(log)
    json.dump(trk.events, open(a.events, "w"), indent=1)
    print(f"frames {i} | final count {trk.count} | mean {1000 * np.mean(proc):.1f} ms/frame "
          f"({1 / np.mean(proc):.0f} fps)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="demo_raw.mp4", help="video file or rtsp:// url")
    p.add_argument("--calib", default="calib.json")
    p.add_argument("--out", default="demo_result.mp4")
    p.add_argument("--log", default="log.csv")
    p.add_argument("--events", default="events.json")
    p.add_argument("--show", action="store_true")
    p.add_argument("--calibrate", action="store_true", help="click 4 belt corners on the first frame")
    p.add_argument("--length", type=float, default=2.0); p.add_argument("--width", type=float, default=0.6)
    p.add_argument("--ppm", type=int, default=400); p.add_argument("--line", type=float, default=1.0)
    a = p.parse_args()
    if a.out.lower() == "none": a.out = ""          # PowerShell cannot pass an empty ""
    if a.calibrate: click_calibration(a.source, a.length, a.width, a.ppm, a.line, a.calib)
    else: run(a)
