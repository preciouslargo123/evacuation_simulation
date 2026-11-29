"""
Reproducible experiments: several replications per configuration, with
controlled seeds. Writes raw results and summary statistics (mean and
standard deviation) to the results/ folder and prints a comparison table.

Examples (run from the project folder):
    python run_experiments.py                         # Low/Moderate/Severe, 10 runs
    python run_experiments.py --set scenarios --runs 5
    python run_experiments.py --set all --runs 10 --agents 45
    python run_experiments.py --set sensitivity --runs 10   # one-at-a-time sensitivity
    python run_experiments.py --set earthquake --runs 10    # PEIS VI-IX
    python run_experiments.py --set quake_cover --runs 10   # drop-cover-hold share
    python run_experiments.py --set sensitivity --baseline "Earthquake - PEIS VIII (Very destructive)"
"""
import argparse
import csv
import os
import statistics
import time

from simulation.scenarios import (
    build_settings, SEVERITY_LEVELS, PRESETS, DEFAULT_PRESET
)
from simulation.engine import Simulation
from simulation import analysis
from simulation.analysis import flatten


DT = 0.05
BASE_SEED = 1000

# Indicators reported in the comparison table: (key, label, decimals)
INDICATORS = [
    ("average_evacuation_time", "Average evacuation time (s)", 1),
    ("total_evacuation_time", "Total evacuation time (s)", 1),
    ("completion_percent", "Evacuation completion (%)", 1),
    ("casualties", "Average casualties", 2),
    ("rescued", "Average rescued by firefighters", 2),
    ("injured", "Average injured survivors", 2),
    ("brigade_arrival_time", "Brigade arrival time (s)", 0),
    ("incapacitated", "Average incapacitated (alive)", 2),
    ("remaining", "Average remaining occupants", 2),
    ("mean_exposure", "Mean hazard exposure (dose)", 3),
    ("falls", "Average falls", 2),
    ("extinguished_cells", "Cells extinguished by firefighters", 0),
    ("peak_density_per_m2", "Peak crowd density (persons/m²)", 2),
    ("fire_cells_total", "Cells burned (burning + burnt)", 0),
    ("floors_on_fire", "Floors reached by fire", 2),
    ("ladder_rescues", "Ladder rescues", 2),
    ("sprinkler_activations", "Sprinkler zones activated", 2),
    ("people_warned_by_wardens", "People warned by wardens", 1),
    ("time_lost_at_lifts", "Time lost waiting at lifts (s, total)", 1),
    ("started_behind_fire", "People starting behind the fire", 2),
    ("sheltered_in_place", "People who sheltered in place", 2),
    ("flashovers", "Rooms that reached flashover", 2),
    ("peak_room_temp", "Hottest room layer (C)", 0),
    ("min_margin", "Smallest ASET - RSET margin (s)", 1),
]

# Indicators for the earthquake sets.
QUAKE_INDICATORS = [
    ("average_evacuation_time", "Average evacuation time (s)", 1),
    ("total_evacuation_time", "Total evacuation time (s)", 1),
    ("completion_percent", "Evacuation completion (%)", 1),
    ("casualties", "Average casualties", 2),
    ("injured", "Average injured survivors", 2),
    ("rescued", "Average rescued by the rescue team", 2),
    ("eq_pga_g", "Peak ground acceleration (g)", 3),
    ("eq_top_floor_g", "Top-floor acceleration (g)", 3),
    ("objects_fallen", "Objects that fell", 1),
    ("doors_jammed", "Doors jammed", 2),
    ("stair_flights_destroyed", "Stair flights destroyed", 2),
    ("took_cover", "People who took cover", 1),
    ("fell_during_shaking", "People who fell during shaking", 2),
    ("people_hit_by_objects", "People hit by falling objects", 2),
    ("injured_by_objects", "People injured by falling objects", 2),
    ("pinned_under_debris", "People pinned under debris", 2),
    ("freed_by_occupants", "Pinned people freed by other occupants", 2),
    ("obstructions_cleared_by_occupants", "Obstructions cleared by occupants", 2),
    ("brigade_arrival_time", "Rescue team arrival time (s)", 0),
    ("fire_after_quake", "Runs with a fire after the quake (share)", 2),
]
QUAKE_SETS = ("earthquake", "quake_cover")
QUAKE_MAX_TIME = 600.0      # rescue team comes only when called: runs need longer


def experiment_sets(agents):
    """Named groups of configurations to compare."""
    severity = [
        (f"{level} fire", build_settings(DEFAULT_PRESET, agent_count=agents, **values))
        for level, values in SEVERITY_LEVELS.items()
    ]
    scenarios = [
        (name, build_settings(name, agent_count=agents))
        for name in PRESETS
    ]
    response = [
        (label, build_settings("Fire - Lobby (Ground floor)", agent_count=agents, **values))
        for label, values in (
            ("Brigade 60 s (default)", {"response_time": 60.0}),
            ("Brigade 120 s", {"response_time": 120.0}),
            ("Brigade 300 s", {"response_time": 300.0}),
            ("No brigade", {"firefighters": 0}),
        )
    ]
    safety = [
        (label, build_settings("Fire - Cafeteria (Ground floor)", agent_count=agents, **values))
        for label, values in (
            ("No wardens, no sprinklers", {"fire_wardens": 0, "sprinklers": 0}),
            ("Wardens only (default)", {"fire_wardens": 1, "sprinklers": 0}),
            ("Sprinklers only", {"fire_wardens": 0, "sprinklers": 1}),
            ("Wardens + sprinklers", {"fire_wardens": 1, "sprinklers": 1}),
        )
    ]
    lifts = [
        (label, build_settings("Fire - Pantry (3rd floor)", agent_count=agents, **values))
        for label, values in (
            ("Nobody uses lifts", {"elevator_users": 0.0}),
            ("10 % try lifts (default)", {"elevator_users": 0.1}),
            ("30 % try lifts", {"elevator_users": 0.3}),
            ("30 % try lifts, no wardens", {"elevator_users": 0.3, "fire_wardens": 0}),
        )
    ]
    base_quake = "Earthquake - PEIS VIII (Very destructive)"
    earthquake = [
        (label, build_settings(base_quake, agent_count=agents, eq_peis=peis))
        for label, peis in (
            ("PEIS VI (Very strong)", 6),
            ("PEIS VII (Destructive)", 7),
            ("PEIS VIII (Very destructive)", 8),
            ("PEIS IX (Devastating)", 9),
        )
    ]
    quake_cover = [
        (label, build_settings(base_quake, agent_count=agents, eq_dch=share))
        for label, share in (
            ("Nobody takes cover", 0.0),
            ("Half take cover", 0.5),
            ("Everyone takes cover", 1.0),
        )
    ]
    return {
        "severity": severity,
        "scenarios": scenarios,
        "response": response,
        "safety": safety,
        "lifts": lifts,
        "earthquake": earthquake,
        "quake_cover": quake_cover,
        "all": severity + scenarios + response + safety + lifts + earthquake + quake_cover,
    }


def run_one(settings, seed, max_time):
    sim = Simulation(settings=settings, seed=seed)
    sim.running = True
    for _ in range(int(max_time / DT)):
        sim.update(DT)
        if sim.finished:
            break
    row = flatten(sim.metrics())
    row["fire_cells_total"] = row["fire_cells"] + row["burnt_cells"]
    if "fire_after_quake" in row:
        row["fire_after_quake"] = int(bool(row["fire_after_quake"]))
    row["finished"] = sim.finished
    row["finish_time"] = sim.finish_time
    row["seed"] = seed
    return row


def summarise(rows, key):
    # Runs where an indicator does not apply (e.g. no floor became
    # untenable, no brigade) are left out of its mean.
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return float("nan"), 0.0
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd


def run_sensitivity(args):
    """One-at-a-time sensitivity analysis around a baseline preset."""
    base, jobs = analysis.plan(args.baseline, {"agent_count": args.agents})
    max_time = args.max_time
    if PRESETS[args.baseline]["settings"].get("hazard") == "Earthquake":
        max_time = max(max_time, QUAKE_MAX_TIME)
    rows = []
    start = time.time()
    total = len(jobs) * args.runs
    for key, label, level, settings in jobs:
        for rep in range(args.runs):
            row = analysis.run_one(settings, BASE_SEED + rep, max_time)
            row.update({"factor": key, "factor_label": label, "level": level})
            rows.append(row)
            print(f"[{len(rows):3d}/{total}] {label:24s} {level:14s} run {rep + 1:2d}: "
                  f"{row['casualties']} deaths, mean evacuation {row['average_evacuation_time']:.1f} s")
    summary = analysis.summarise(rows, jobs)

    raw_path = "results/sensitivity_runs.csv"
    keys = sorted({k for r in rows for k in r})
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    sum_path = "results/sensitivity_summary.csv"
    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["factor", "level", "runs"] + [f"{o}_{s}" for o, _, _ in analysis.OUTCOMES
                                                  for s in ("mean", "ci95")])
        for e in summary["settings"]:
            w.writerow([e["factor_label"], e["level"], e["runs"]] +
                       [v for o, _, _ in analysis.OUTCOMES
                        for v in (e[o]["mean"], e[o]["ci"])])
    for o, _, _ in analysis.OUTCOMES:
        with open(f"results/sensitivity_{o}.svg", "w", encoding="utf-8") as f:
            f.write(analysis.tornado_svg(summary, o))

    print(f"\nBaseline: {args.baseline}  ({args.runs} runs per setting, seeds "
          f"{BASE_SEED}-{BASE_SEED + args.runs - 1}, {time.time() - start:.0f} s)")
    for o, label, _ in analysis.OUTCOMES[:3]:
        print(f"\nRanked effect on {label} (change of the mean from the baseline):")
        for fct in sorted(summary["factors"], key=lambda f: -f["effect"][o]["range"]):
            e = fct["effect"][o]
            print(f"  {fct['label']:26s} {e['low']:+8.2f} .. {e['high']:+8.2f}")
    print(f"\nSaved {raw_path}, {sum_path} and results/sensitivity_<outcome>.svg charts")


def main():
    parser = argparse.ArgumentParser(description="Evacuation experiments")
    parser.add_argument("--set", choices=["severity", "scenarios", "response", "safety", "lifts",
                                          "earthquake", "quake_cover", "all", "sensitivity"],
                        default="severity")
    parser.add_argument("--baseline", default=analysis.DEFAULT_BASELINE,
                        help="preset used as the baseline of --set sensitivity")
    parser.add_argument("--runs", type=int, default=10,
                        help="replications per configuration")
    parser.add_argument("--agents", type=int, default=45)
    parser.add_argument("--max-time", type=float, default=420.0)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    if args.set == "sensitivity":
        return run_sensitivity(args)
    configs = experiment_sets(args.agents)[args.set]
    indicators = QUAKE_INDICATORS if args.set in QUAKE_SETS else INDICATORS
    max_time = max(args.max_time, QUAKE_MAX_TIME) if args.set in QUAKE_SETS else args.max_time

    raw = []
    start = time.time()
    for label, settings in configs:
        for rep in range(args.runs):
            # Same seeds for every configuration (common random numbers),
            # so differences come from the settings, not the occupants.
            seed = BASE_SEED + rep
            row = run_one(settings, seed, max_time if settings.get("hazard") != "Earthquake"
                          else max(max_time, QUAKE_MAX_TIME))
            row["configuration"] = label
            for key in ("hazard_intensity", "fire_spread", "smoke_amount",
                        "fire_origin", "alarm_delay", "pre_movement_median",
                        "panic_sensitivity", "firefighters", "response_time",
                        "mobility_impaired", "eq_peis", "eq_dch"):
                row[key] = settings[key]
            row["blocked"] = "+".join(settings["blocked"]) or "none"
            raw.append(row)
            print(f"{label:38s} run {rep + 1:2d}/{args.runs}: "
                  f"{row['evacuated']:3d} evacuated, {row['casualties']} casualties, "
                  f"avg {row['average_evacuation_time']:5.1f}s")

    raw_path = f"results/experiment_{args.set}_runs.csv"
    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw[0].keys()))
        writer.writeheader()
        writer.writerows(raw)

    # Summary: one row per configuration, mean and SD of every indicator.
    labels = [label for label, _ in configs]
    grouped = {label: [r for r in raw if r["configuration"] == label]
               for label in labels}
    summary = []
    for label in labels:
        rows = grouped[label]
        entry = {"configuration": label, "runs": len(rows)}
        for key, _, _ in indicators:
            mean, sd = summarise(rows, key)
            entry[f"{key}_mean"] = round(mean, 4)
            entry[f"{key}_sd"] = round(sd, 4)
        entry["runs_with_casualties"] = sum(r["casualties"] > 0 for r in rows)
        summary.append(entry)

    summary_path = f"results/experiment_{args.set}_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    # Comparison table (mean ± SD), also saved as Markdown for the report.
    lines = []
    header = "| Indicator | " + " | ".join(labels) + " |"
    lines.append(header)
    lines.append("|---" * (len(labels) + 1) + "|")
    for key, title, decimals in indicators:
        cells = []
        for label in labels:
            mean, sd = summarise(grouped[label], key)
            cells.append(f"{mean:.{decimals}f} ± {sd:.{decimals}f}")
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    lines.append(
        "| Runs with at least one casualty | "
        + " | ".join(f"{sum(r['casualties'] > 0 for r in grouped[l])}/{len(grouped[l])}"
                     for l in labels)
        + " |"
    )
    table = "\n".join(lines)

    table_path = f"results/experiment_{args.set}_table.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(f"{args.runs} runs per configuration, {args.agents} occupants, "
                f"seeds {BASE_SEED}-{BASE_SEED + args.runs - 1}\n\n")
        f.write(table + "\n")

    print("\n" + table)
    print(f"\nSaved {raw_path}, {summary_path} and {table_path} "
          f"({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()