"""Compare system output with simulator ground truth."""
import json, csv, sys
import numpy as np

gt = json.load(open("gt.json"))
ev = json.load(open("events.json"))
log = list(csv.DictReader(open("log.csv")))
fps = gt["fps"]

print(f"COUNT      truth {gt['total']}  system {len(ev)}  (net {log[-1]['count']})")

# belt speed (system value is a ~2-frame-lagged median -> compare with 2-frame shift)
v_gt = np.array(gt["belt_speed"]); v_sys = np.array([float(r["belt_speed_mps"]) for r in log])
lag = 2
err = v_sys[lag:] - v_gt[:-lag]
moving = v_gt[:-lag] > 0.05
print(f"BELT SPEED MAE {np.abs(err).mean():.3f} m/s overall | {np.abs(err[moving]).mean():.3f} moving | "
      f"stopped-phase max |v| {np.abs(v_sys[(v_gt < 0.001)][5:]).max():.3f}")

# per-object speed: match by crossing time
used, errs, missing = set(), [], 0
for o in gt["objects"]:
    m = [(abs(e["t"] - o["t_cross"]), k) for k, e in enumerate(ev) if k not in used]
    if not m: missing += 1; continue
    d, k = min(m)
    if d > 0.5: missing += 1; continue
    used.add(k)
    s = ev[k]["speed"]
    if s is not None: errs.append((s - o["speed"], o["slip"]))
e = np.array([x[0] for x in errs])
print(f"OBJECT SPEED  matched {len(errs)}/{gt['total']}  MAE {np.abs(e).mean():.3f} m/s  "
      f"p90 {np.percentile(np.abs(e), 90):.3f}  | unmatched truth {missing}  false events {len(ev) - len(used)}")
sl = [x[0] for x in errs if x[1]]
if sl: print(f"   slipping objects: MAE {np.abs(sl).mean():.3f} m/s (n={len(sl)}) - they really do move slower than the belt")
