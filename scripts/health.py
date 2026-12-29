"""health.py [--mark]: flags runs slowed from outside. Uses only running counts and completions, never the arm. See RULES.md."""
import glob, json, os, sys

LIMIT = float(os.environ.get("HEALTH_LIMIT", 8.0))
for f in sorted(glob.glob(os.environ.get("HEALTH_GLOB", "results/r[0-9]*-s[0-9].json"))):
    r = json.load(open(f))
    t0, res = r["t0"], []
    for k in range(0, 400, 10):
        ss = [s for s in r["samples"] if k <= s["t"] - t0 < k + 10]
        run = sum(s[w]["num_requests_running"] for s in ss for w in s if w != "t") / max(1, len(ss))
        done = sum(k <= y["t_end"] - t0 < k + 10 for y in r["rows"])
        if run > 6 and len(ss) > 10:
            res.append(run * 10 / max(done, 1))
    bad = max(res) > LIMIT
    print(f"{os.path.basename(f):<22} max {max(res):5.1f} s  {'SLOWED' if bad else 'ok'}")
    if bad and "--mark" in sys.argv:
        os.rename(f, f[:-5] + "-invalid-slowed.json")
