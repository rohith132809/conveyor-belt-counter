"""
simulate.py - builds a CCTV-like video of a conveyor belt (off-angle, noisy, 960x540)
plus ground truth, so the counting/speed system can be tested against known answers.

Real-line problems that are deliberately included:
  * objects touching each other (gap ~ 0)       * uneven spacing
  * belt ramps down, runs slow, STOPS, restarts * lighting dip, flicker, moving shadow
  * a few objects slip on the belt (move slower than the belt)
  * low-contrast objects (grey / black on a dark belt), camera noise + blur + compression

Outputs: demo_raw.mp4, calib.json, gt.json
"""
import cv2, json, argparse
import numpy as np

PPM, L, W = 400, 2.0, 0.6                 # world px per metre, ROI length / width (m)
WW, WH = int(L * PPM), int(W * PPM)       # 800 x 240 plan-view ROI
PAD = 160                                 # belt continues beyond ROI on both sides
FW, FH, FPS = 960, 540, 25
LINE_M = 1.0                              # counting line (m from ROI left edge)
# ROI corners as seen by the camera (TL,TR,BR,BL) -> off-angle view
IMG_PTS = np.float32([[140, 210], [850, 165], [905, 370], [70, 435]])
WORLD_PTS = np.float32([[0, 0], [WW, 0], [WW, WH], [0, WH]])

KNOTS = [(0, .5), (15, .5), (18, .3), (24, .3), (26, 0), (32, 0), (35, .6),
         (50, .6), (53, .4), (60, .4)]


def belt_speed(t):
    v = np.interp(t, [k[0] for k in KNOTS], [k[1] for k in KNOTS])
    return v * (1 + 0.03 * np.sin(2 * np.pi * t / 4))


PALETTE = [(88, 130, 170), (88, 130, 170), (88, 130, 170), (40, 120, 230), (200, 110, 50),
           (80, 170, 70), (215, 215, 210), (50, 50, 200), (35, 35, 40), (120, 120, 125),
           (60, 200, 230), (150, 80, 150)]


def make_objects(rng, total_travel):
    objs, r = [], -0.05
    while r > -(total_travel + 0.3):
        w, h = rng.uniform(.09, .19), rng.uniform(.09, .21)
        slip = rng.random() < 0.10
        k = 0.9 if slip else 1.0
        left = r - w
        y = rng.uniform(h / 2 + .03, W - h / 2 - .03)
        objs.append(dict(id=len(objs), w=w, h=h, xc0=left + w / 2, yc=y, k=k,
                         color=PALETTE[rng.integers(len(PALETTE))], tape=bool(rng.random() < .5)))
        r = left - (0.5 if slip else (0.004 if rng.random() < .30 else rng.uniform(.05, .45)))
    return objs


def belt_texture(rng):
    base = np.array([66, 70, 68], np.float32)
    n = rng.normal(0, 1, (WH, 400, 3)).astype(np.float32)
    big = np.tile(n, (1, 3, 1))
    coarse = cv2.GaussianBlur(big, (0, 0), 4)[:, 400:800] * 38
    fine = cv2.GaussianBlur(big, (0, 0), 1)[:, 400:800] * 5
    tex = base + coarse + fine
    for x in (0, 100, 200, 300):                       # cleats / seams
        tex[:, x:x + 3] *= 0.6
    for _ in range(25):                                # scuffs
        cv2.circle(tex, (int(rng.integers(400)), int(rng.integers(WH))), int(rng.integers(2, 7)),
                   tuple(float(c) for c in base * rng.uniform(.6, 1.3)), -1)
    return np.tile(np.clip(tex, 0, 255), (1, 4, 1))    # 1600 wide, period 400


def background(rng):
    bg = np.full((FH, FW, 3), (95, 98, 100), np.float32)
    bg += cv2.GaussianBlur(rng.normal(0, 1, (FH, FW, 3)).astype(np.float32), (0, 0), 6) * 25
    return bg


def main(a):
    rng = np.random.default_rng(a.seed)
    n = int(a.seconds * FPS)
    ts = np.arange(n) / FPS
    v = belt_speed(ts)
    D = np.cumsum(v / FPS)                      # belt displacement (m) after each frame
    objs = make_objects(rng, D[-1])
    tex = belt_texture(rng)
    bg = background(rng)

    T = np.float32([[1, 0, PAD], [0, 1, 0], [0, 0, 1]])           # canvas px -> world px
    H_w2c = cv2.getPerspectiveTransform(WORLD_PTS, IMG_PTS)
    H_canvas = H_w2c @ np.linalg.inv(T)
    CW = WW + 2 * PAD
    # rails + machine frame (static, outside the belt)
    for y0, y1 in ((-30, 0), (WH, WH + 30)):
        quad = np.float32([[[-PAD - 200, y0], [WW + PAD + 200, y0], [WW + PAD + 200, y1], [-PAD - 200, y1]]])
        cv2.fillConvexPoly(bg, cv2.perspectiveTransform(quad, H_w2c)[0].astype(np.int32), (150, 152, 150))
    cv2.line(bg, (0, 60), (FW, 40), (40, 200, 230), 6)           # yellow floor line
    yy, xx = np.mgrid[0:FH, 0:FW]
    vign = (1 - 0.18 * (((xx - FW / 2) / (FW / 2)) ** 2 + ((yy - FH / 2) / (FH / 2)) ** 2) / 2)[..., None]
    mask_belt = cv2.warpPerspective(np.ones((WH, CW), np.float32), H_canvas, (FW, FH))[..., None]
    xs_c = np.arange(CW, dtype=np.float32) - PAD
    ys_c = np.arange(WH, dtype=np.float32)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(a.out, fourcc, FPS, (FW, FH))
    for i, t in enumerate(ts):
        shift = (D[i] * PPM) % 400
        M = np.float32([[1, 0, -shift], [0, 1, 0]])
        canvas = cv2.warpAffine(tex, M, (CW, WH), flags=cv2.INTER_LINEAR).copy()
        shadow = np.zeros((WH, CW), np.float32)
        vis = []
        for o in objs:
            xc = (o['xc0'] + o['k'] * D[i]) * PPM + PAD
            if -60 < xc - PAD < WW + 60 + 60:
                vis.append((o, xc))
        for o, xc in vis:
            x0, x1 = int(round(xc - o['w'] * PPM / 2)), int(round(xc + o['w'] * PPM / 2))
            y0, y1 = int(round((o['yc'] - o['h'] / 2) * PPM)), int(round((o['yc'] + o['h'] / 2) * PPM))
            cv2.rectangle(shadow, (x0 + 4, y0 + 5), (x1 + 4, y1 + 5), 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), 3)
        canvas *= (1 - 0.35 * shadow)[..., None]
        for o, xc in vis:
            x0, x1 = int(round(xc - o['w'] * PPM / 2)), int(round(xc + o['w'] * PPM / 2))
            y0, y1 = int(round((o['yc'] - o['h'] / 2) * PPM)), int(round((o['yc'] + o['h'] / 2) * PPM))
            c = np.array(o['color'], np.float32)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), c.tolist(), -1)
            cv2.rectangle(canvas, (x0 + 3, y0 + 3), (x1 - 3, y0 + 8), np.clip(c * 1.12, 0, 255).tolist(), -1)
            if o['tape']:
                xm = (x0 + x1) // 2
                cv2.rectangle(canvas, (xm - 5, y0), (xm + 5, y1), np.clip(c * 1.35 + 20, 0, 255).tolist(), -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (c * 0.35).tolist(), 2)
        # lighting: slow flicker, a dip, a moving shadow band
        g = 1 + 0.05 * np.sin(2 * np.pi * 0.3 * t)
        if 40 <= t <= 46:
            g *= 1 - 0.40 * np.sin(np.pi * (t - 40) / 6) ** 2
        amp = 0.30 * np.sin(np.pi * (t - 20) / 12) if 20 <= t <= 32 else 0
        xs = 100 + (t - 20) / 12 * 700
        band = 1 - amp * np.exp(-((xs_c - xs) / 90) ** 2)
        canvas *= (g * band[None, :, None] * (0.95 + 0.1 * ys_c[:, None, None] / WH))
        warped = cv2.warpPerspective(canvas, H_canvas, (FW, FH), flags=cv2.INTER_LINEAR)
        frame = bg * g * (1 - mask_belt) + warped * mask_belt
        frame *= vign
        frame = cv2.GaussianBlur(frame, (0, 0), 0.8)
        frame += rng.normal(0, 3.5, frame.shape).astype(np.float32)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        cv2.putText(frame, f"CAM 03  2026-12-09 14:{32 + int(t) // 60:02d}:{int(t) % 60:02d}", (14, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
        out.write(frame)
    out.release()

    # ground truth: crossing of the counting line by the object centre
    gt_objs = []
    for o in objs:
        xc = o['xc0'] + o['k'] * D
        idx = np.where(xc >= LINE_M)[0]
        if len(idx):
            j = idx[0]
            if j > 0:
                tc = ts[j - 1] + (LINE_M - xc[j - 1]) / (xc[j] - xc[j - 1]) / FPS
                gt_objs.append(dict(id=o['id'], t_cross=float(tc), speed=float(o['k'] * np.interp(tc, ts, v)),
                                    slip=o['k'] < 1))
    json.dump(dict(fps=FPS, belt_speed=v.tolist(), total=len(gt_objs), objects=gt_objs),
              open(a.gt, "w"))
    json.dump(dict(image_points=IMG_PTS.tolist(), length_m=L, width_m=W, ppm=PPM, line_m=LINE_M),
              open(a.calib, "w"), indent=1)
    print(f"{n} frames, {len(gt_objs)} objects cross the line, belt travel {D[-1]:.1f} m")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="demo_raw.mp4")
    p.add_argument("--gt", default="gt.json")
    p.add_argument("--calib", default="calib.json")
    main(p.parse_args())
