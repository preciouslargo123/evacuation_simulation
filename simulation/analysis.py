"""
One-at-a-time sensitivity analysis of the fire evacuation model.

Starting from one baseline scenario, each factor is changed on its own to
a lower and/or higher value while everything else stays at the baseline.
Every setting is run with the same seeds (common random numbers), so the
differences come from the factor and not from different occupants.
For each setting the mean and a 95 % confidence interval (t distribution)
of each outcome are reported; factors are ranked by how far their levels
move the mean away from the baseline (shown as a "tornado" chart).

Used by run_experiments.py (--set sensitivity) and by the browser
(Analysis tab, web_app.py).
"""
import math
import statistics

from simulation.engine import Simulation
from simulation.scenarios import build_settings

DT = 0.05
BASE_SEED = 1000
MAX_TIME = 420.0
DEFAULT_BASELINE = "Fire - Cafeteria (Ground floor)"

# (setting, label, [(level label, value), ...]) - values other than the
# baseline's own value. Binary factors have one alternative.
FACTORS = [
    ("fire_wardens", "Fire wardens", [("none", 0), ("one per floor", 1)]),
    ("sprinklers", "Sprinklers", [("none", 0), ("installed", 1)]),
    ("alarm_delay", "Alarm delay", [("0 s", 0.0), ("60 s", 60.0), ("120 s", 120.0)]),
    ("response_time", "Brigade response time", [("30 s", 30.0), ("60 s", 60.0), ("180 s", 180.0)]),
    ("pre_movement_median", "Reaction time (median)", [("10 s", 10.0), ("20 s", 20.0), ("60 s", 60.0)]),
]

# Earthquake baselines: factors that matter for an earthquake.
QUAKE_FACTORS = [
    ("eq_peis", "Intensity (PEIS)", [("VI", 6), ("VII", 7), ("VIII", 8)]),
    ("eq_dch", "Drop, cover and hold", [("nobody", 0.0), ("half", 0.5), ("everyone", 1.0)]),
    ("fire_wardens", "Fire wardens", [("none", 0), ("one per floor", 1)]),
    ("response_time", "Rescue team response time", [("30 s", 30.0), ("60 s", 60.0), ("180 s", 180.0)]),
    ("pre_movement_median", "Reaction time after the shaking",
     [("10 s", 10.0), ("20 s", 20.0), ("60 s", 60.0)]),
]


def factors_for(settings):
    """Factor list for a baseline (earthquake or fire)."""
    if settings and settings.get("hazard") == "Earthquake":
        return QUAKE_FACTORS
    return FACTORS


# Outcomes that can be compared: (metric key, label, lower is better)
OUTCOMES = [
    ("casualties", "Deaths", True),
    ("average_evacuation_time", "Mean evacuation time (s)", True),
    ("total_evacuation_time", "Last person out (s)", True),
    ("injured", "Injured survivors", True),
    ("mean_exposure", "Mean dose (FED)", True),
    ("min_margin", "Smallest ASET - RSET margin (s)", False),
]

# Two-sided 95 % t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        19: 2.093, 24: 2.064, 29: 2.045, 39: 2.023, 49: 2.010}


def t95(df):
    if df <= 0:
        return float("nan")
    if df in _T95:
        return _T95[df]
    keys = sorted(_T95)
    for k in keys:
        if k >= df:
            return _T95[k]
    return 1.96


def flatten(metrics):
    """Add per-floor ASET/RSET columns and the smallest margin to a metrics row."""
    row = dict(metrics)
    floors = row.pop("aset_rset", []) or []
    margins = []
    for item in floors:
        f = item["floor"]
        row[f"floor{f}_aset"] = item["aset"]
        row[f"floor{f}_rset"] = item["rset"]
        row[f"floor{f}_margin"] = item["margin"]
        row[f"floor{f}_still_on_floor_at_aset"] = item["still_on_floor_at_aset"]
        if item["margin"] is not None:
            margins.append(item["margin"])
    row["min_margin"] = min(margins) if margins else None
    return row


def run_one(settings, seed, max_time=MAX_TIME, should_stop=None):
    sim = Simulation(settings=settings, seed=seed)
    sim.running = True
    for _ in range(int(max_time / DT)):
        sim.update(DT)
        if sim.finished or (should_stop and should_stop()):
            break
    row = flatten(sim.metrics())
    row["seed"] = seed
    row["finished"] = sim.finished
    return row


def plan(baseline=DEFAULT_BASELINE, overrides=None):
    """List of (factor key, factor label, level label, settings) to run.
    The first entry is the baseline."""
    base = build_settings(baseline, **(overrides or {}))
    jobs = [("baseline", "Baseline", "baseline", base)]
    for key, label, levels in factors_for(base):
        for level_label, value in levels:
            if base.get(key) == value:
                continue
            s = dict(base)
            s[key] = value
            jobs.append((key, label, level_label, s))
    return base, jobs


def stats(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "ci": None, "sd": None}
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    ci = t95(n - 1) * sd / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": mean, "ci": ci, "sd": sd}


def summarise(rows, jobs):
    """Per setting: mean and 95 % CI of each outcome. Per factor: the
    largest change of the mean from the baseline (for ranking)."""
    by_job = {}
    for r in rows:
        by_job.setdefault((r["factor"], r["level"]), []).append(r)
    settings = []
    for key, label, level, _ in jobs:
        rs = by_job.get((key, level), [])
        entry = {"factor": key, "factor_label": label, "level": level, "runs": len(rs)}
        for o, _, _ in OUTCOMES:
            entry[o] = stats([r.get(o) for r in rs])
        settings.append(entry)
    base = next((e for e in settings if e["factor"] == "baseline"), None)
    factors = []
    flist = factors_for(jobs[0][3]) if jobs else FACTORS
    for key, label, _ in flist:
        levels = [e for e in settings if e["factor"] == key]
        if not levels or base is None:
            continue
        effect = {}
        for o, _, _ in OUTCOMES:
            b = base[o]["mean"]
            deltas = [e[o]["mean"] - b for e in levels if e[o]["mean"] is not None and b is not None]
            effect[o] = {"low": min(deltas + [0.0]), "high": max(deltas + [0.0]),
                         "range": (max(deltas + [0.0]) - min(deltas + [0.0])) if deltas else 0.0}
        factors.append({"factor": key, "label": label, "effect": effect,
                        "levels": [e["level"] for e in levels]})
    return {"settings": settings, "factors": factors,
            "baseline_level": {f[0]: base_value_label(f, jobs) for f in flist}}


def base_value_label(factor, jobs):
    key, _, levels = factor
    base = jobs[0][3]
    for level_label, value in levels:
        if base.get(key) == value:
            return level_label
    return str(base.get(key))


def tornado_svg(summary, outcome):
    """Ranked horizontal bar chart (SVG text) of each factor's effect on one
    outcome: bars run from the lowest to the highest change of the mean
    versus the baseline."""
    label = next(l for o, l, _ in OUTCOMES if o == outcome)
    base = next(e for e in summary["settings"] if e["factor"] == "baseline")[outcome]["mean"]
    items = sorted(summary["factors"], key=lambda f: -f["effect"][outcome]["range"])
    W, row, left, top = 600, 46, 190, 62
    H = top + row * len(items) + 50
    span = max([abs(f["effect"][outcome]["low"]) for f in items]
               + [abs(f["effect"][outcome]["high"]) for f in items] + [1e-9])
    mid = left + (W - left - 20) / 2
    scale = (W - left - 20) / 2 / span * 0.62          # room for the numbers
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Arial" font-size="15">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="18" font-weight="bold">'
           f'Sensitivity: {label}</text>',
           f'<text x="{W / 2}" y="40" text-anchor="middle" fill="#555">change of the mean from the baseline '
           f'({base:.2f})</text>' if base is not None else '',
           f'<line x1="{mid}" y1="{top - 6}" x2="{mid}" y2="{H - 40}" stroke="#333"/>']
    for i, f in enumerate(items):
        e = f["effect"][outcome]
        y = top + i * row
        x0, x1 = mid + e["low"] * scale, mid + e["high"] * scale
        out.append(f'<text x="{left - 10}" y="{y + 20}" text-anchor="end">{f["label"]}</text>')
        if e["low"] < 0:
            out.append(f'<rect x="{x0:.1f}" y="{y + 6}" width="{mid - x0:.1f}" height="22" fill="#3f7fd0"/>')
        if e["high"] > 0:
            out.append(f'<rect x="{mid:.1f}" y="{y + 6}" width="{x1 - mid:.1f}" height="22" fill="#d9534f"/>')
        tx = max(x1, mid) + 6
        out.append(f'<text x="{tx:.1f}" y="{y + 22}" fill="#333" font-size="13">'
                   f'{e["low"]:+.1f} / {e["high"]:+.1f}</text>')
    out.append(f'<text x="{mid}" y="{H - 18}" text-anchor="middle" fill="#555">'
               f'blue: lower than baseline, red: higher than baseline</text>')
    out.append("</svg>")
    return "\n".join(out)