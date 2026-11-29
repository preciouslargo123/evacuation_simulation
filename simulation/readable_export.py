"""
Readable export of one simulation run.

The dashboard's CSV button writes three files to results/:

  run_<time>_summary.csv     the run as a report: one item per row, grouped
                             into sections, with units and a plain-English
                             explanation of every number
  run_<time>_timeline.csv    second-by-second counts with clear column names
                             (for line charts in Excel)
  raw/run_<time>_raw.csv     the original one-row, code-named file, kept for
                             combining many runs in a spreadsheet or Python

All files are UTF-8 with a byte-order mark so Excel shows symbols such as
degrees C correctly.
"""

import csv
import os
import re

from simulation.scenarios import FIRE_ORIGINS


# -------------------------------------------------
# FORMATTING HELPERS
# -------------------------------------------------
def clock(seconds):
    """58.3 -> '0:58'  (minutes:seconds)."""
    if seconds is None:
        return "-"
    s = int(round(float(seconds)))
    return f"{s // 60}:{s % 60:02d}"


def secs(seconds):
    """Seconds shown with the clock time, e.g. '58 s (0:58)'."""
    if seconds is None:
        return "did not happen"
    return f"{float(seconds):.0f} s ({clock(seconds)})"


def pct(share):
    return f"{100 * float(share):.0f}%"


def yes_no(v):
    return "Yes" if int(v) else "No"


def times(v):
    return f"{float(v):.2f}x".replace(".00x", "x")


TIME_OF_DAY = {0: "Working hours", 1: "Lunchtime", 2: "Evening"}
PEIS = {5: "V - Strong", 6: "VI - Very strong", 7: "VII - Destructive",
        8: "VIII - Very destructive", 9: "IX - Devastating"}
EQ_FIRE = {0: "Never", 1: "HAZUS chance (realistic, usually none)",
           2: "Always (gas leak / damaged wiring)"}
BRIGADE_MODE = {
    None: "No fire brigade",
    "offensive": "Offensive - crews went inside to fight the fire",
    "defensive": "Defensive - fought from outside (too dangerous to enter)",
}


def origin_label(value):
    if isinstance(value, (list, tuple)):
        return f"Placed by hand: floor {value[0] + 1}, cell ({value[1]}, {value[2]})"
    entry = FIRE_ORIGINS.get(value)
    return entry["label"] if entry else str(value)


# -------------------------------------------------
# SETTINGS: label, how to show the value, what it means
# -------------------------------------------------
SETTINGS = [
    # (key, label, formatter, meaning)
    ("hazard", "Scenario type", str, "Fire, Earthquake, or Drill (no hazard)"),
    ("eq_peis", "Earthquake intensity (PEIS)", lambda v: PEIS.get(int(v), v),
     "PHIVOLCS Earthquake Intensity Scale at the building"),
    ("eq_duration", "Main shock duration", secs, "Seconds of shaking"),
    ("eq_aftershocks", "Aftershocks", yes_no, "Felt aftershocks (Bath's and Omori's laws)"),
    ("eq_fire", "Fire after the earthquake", lambda v: EQ_FIRE.get(int(v), v), ""),
    ("eq_dch", "People who drop, cover and hold", pct, "The rest freeze or try to run out"),
    ("eq_warning", "Earthquake early warning", yes_no, "Alarm a few seconds before the shaking"),
    ("fire_origin", "Where the fire started", origin_label, ""),
    ("agent_count", "Occupants in the building", lambda v: f"{int(v)} people", ""),
    ("time_of_day", "Time of day", lambda v: TIME_OF_DAY.get(int(v), v),
     "Lunchtime puts half the people in the cafeteria; evening has fewer people"),
    ("hazard_intensity", "Fire strength", times, "1x = normal office fire; scales spread and smoke"),
    ("fire_spread", "Extra fire spread speed", times, "Multiplies how fast flames spread"),
    ("smoke_amount", "Extra smoke production", times, "Multiplies how much smoke the fire makes"),
    ("alarm_delay", "Alarm delay", secs, "Time from ignition to the alarm sounding"),
    ("pre_movement_median", "Typical reaction time", secs,
     "Median time people take to start leaving after the alarm"),
    ("walking_speed", "Walking speed", times, "1x = normal adult walking speeds"),
    ("panic_sensitivity", "Panic sensitivity", times, "0 = everyone stays calm"),
    ("blocked", "Exits / stairs out of use",
     lambda v: ", ".join(x.replace("_", " ") for x in v) if v else "None", ""),
    ("sprinklers", "Automatic sprinklers", yes_no, ""),
    ("fire_wardens", "Fire wardens per floor", lambda v: str(int(v)), ""),
    ("warden_absence", "Chance a warden is absent", pct, ""),
    ("doors_propped", "Stair fire doors wedged open", pct, "Share of stair doors propped open"),
    ("power_failure", "Power failure (lights go out)", yes_no, ""),
    ("mobility_impaired", "Wheelchair / limited-mobility users", pct, "Share of occupants"),
    ("elevator_users", "People who head for the lifts", pct, "Share of upper-floor occupants"),
    ("groups", "People in groups", pct, "Share who leave together with friends or colleagues"),
    ("visitors", "Visitors", pct, "Share who only know the main (west) entrance"),
    ("trapped_max", "People who may start behind the fire", lambda v: f"up to {int(v)}", ""),
    ("firefighters", "Firefighters dispatched", lambda v: str(int(v)), "0 = no fire brigade"),
    ("response_time", "Fire brigade response time", secs, "Median time from alarm to arrival"),
    ("response_variability", "Response time variability", pct, ""),
    ("ladder_truck", "Aerial ladder truck", yes_no, ""),
    ("ff_lift", "Firefighters may use the firefighting lift", yes_no, ""),
    ("ambulances", "Ambulances", lambda v: str(int(v)), ""),
    ("ems_delay", "Ambulance delay after first fire truck", secs, ""),
    ("leave_bodies", "Deceased left in place for investigators", yes_no, ""),
]


# -------------------------------------------------
# SUMMARY FILE
# -------------------------------------------------
def summary_rows(preset, seed, settings, m, event_log):
    """[(section, item, value, meaning)] for the readable summary."""
    rows = []

    def add(section, item, value, meaning=""):
        rows.append((section, item, value, meaning))

    quake = settings.get("hazard") == "Earthquake"
    total = m["total"]
    rescued = m["rescued"]
    self_out = m["evacuated"] - rescued
    dead = m["casualties"]
    still_in = m["remaining"]

    # ---- 1. Bottom line ----------------------------------------------
    S = "1. Bottom line"
    lines = [f"{total} people were in the building."]
    if quake:
        lines.insert(0, f"Earthquake of intensity PEIS {PEIS.get(m['eq_peis'], m['eq_peis'])}: "
                        f"{m['eq_pga_g']:.2f} g at the ground, {m['eq_top_floor_g']:.2f} g on the "
                        f"top floor, shaking until {clock(m['eq_shaking_end'])}.")
    parts = [f"{self_out} got out on their own"]
    if rescued:
        parts.append(f"{rescued} were rescued by " + ("the rescue team" if quake else "firefighters"))
    parts.append(f"{dead} died" if dead else "nobody died")
    lines.append(", ".join(parts[:-1]) + " and " + parts[-1] + ".")
    if still_in:
        lines.append(f"{still_in} were still inside (alive) when the file was exported.")
    if m["total_evacuation_time"]:
        lines.append(f"The last person to get out on their own left at {clock(m['total_evacuation_time'])} "
                     f"(average {clock(m['average_evacuation_time'])}).")
    if quake:
        lines.append(f"{m['objects_fallen']} objects fell, {m['furniture_toppled']} pieces of "
                     f"furniture toppled, {m['doors_jammed']} door(s) jammed; "
                     f"{m['injured_by_objects']} people were injured by falling objects and "
                     f"{m['fell_during_shaking']} fell during the shaking.")
        if m.get("fire_after_quake"):
            lines.append(f"A fire broke out after the earthquake at {clock(m['fire_ignition_time'])}.")
    if settings.get("hazard") == "Fire" or (quake and m.get("fire_after_quake")):
        text = f"The fire reached {m['floors_on_fire']} floor(s) and {m['flashovers']} room(s) or corridor area(s) flashed over"
        if m.get("peak_room_temp") is not None:
            text += f"; the hottest room reached {m['peak_room_temp']:.0f} C"
        lines.append(text + ".")
        if m["fire_cells"] == 0 and m["burnt_cells"]:
            lines.append("The fire was out when the file was exported.")
    for i, text in enumerate(lines, 1):
        add(S, f"Summary {i}", text)

    # ---- 2. Run details ------------------------------------------------
    S = "2. Run details"
    add(S, "Scenario preset", preset)
    add(S, "Random seed", seed,
        "Use the same seed and settings to reproduce this exact run")
    add(S, "Simulated time when exported", secs(m["time"]))

    # ---- 3. Settings ---------------------------------------------------
    S = "3. Settings used"
    eq_only = {"eq_peis", "eq_duration", "eq_aftershocks", "eq_fire", "eq_dch", "eq_warning"}
    fire_only = {"fire_origin", "alarm_delay", "trapped_max"}
    for key, label, fmt, meaning in SETTINGS:
        if key not in settings:
            continue
        if key in eq_only and not quake:
            continue
        if key in fire_only and quake:
            continue
        try:
            value = fmt(settings[key])
        except (TypeError, ValueError):
            value = settings[key]
        add(S, label, value, meaning)

    # ---- 4. People -----------------------------------------------------
    S = "4. What happened to the people"
    add(S, "Occupants", total)
    add(S, "Got out on their own", self_out)
    add(S, "Rescued by firefighters", rescued, "Carried or led out, or taken down the ladder")
    add(S, "  of whom rescued by ladder", m["ladder_rescues"])
    add(S, "Died", dead, "Received a lethal dose of smoke and heat")
    add(S, "Injured but survived", m["injured"])
    add(S, "Fell on the way out", m["falls"])
    add(S, "Still inside, alive", still_in, "At the moment of export")
    add(S, "  of whom unable to move", m["incapacitated"])
    add(S, "  of whom waiting to be rescued", m["awaiting_rescue"])
    add(S, "Started behind the fire", m["started_behind_fire"], "Their way out passed the fire")
    add(S, "Sheltered in a room and called for help", m["sheltered_in_place"])
    add(S, "Share of people safe", f"{m['completion_percent']:.1f}%", "Got out or rescued, out of everyone")

    # ---- 5. Evacuation -------------------------------------------------
    S = "5. Evacuation"
    add(S, "Average time to get out", secs(m["average_evacuation_time"]),
        "Average for people who got out on their own")
    add(S, "Last person out on their own", secs(m["total_evacuation_time"]),
        "Total evacuation time")
    add(S, "Highest crowd density", f"{m['peak_density_per_m2']:.2f} people per m2",
        "Densest 1.5 m x 1.5 m area; above about 4 per m2 movement nearly stops")
    add(S, "Average smoke-and-heat dose", f"{m['mean_exposure']:.2f}",
        "FED dose: 0 = none, 0.3 = injured, 1.0 = unable to move, 2.0 = fatal (typical person; average over everyone)")
    add(S, "Average panic of people still inside", f"{m['mean_panic']:.2f}", "At the moment of export; 0 = calm, 1 = maximum (0 if nobody is left inside)")
    add(S, "People in groups", m["people_in_groups"])
    add(S, "Time spent waiting for group members", secs(m["time_waiting_for_group"]),
        "Added up over everyone")
    add(S, "People who left their group behind", m["left_group_behind"])
    add(S, "Time slowed by firefighters coming up the stairs", secs(m["time_slowed_by_counterflow"]),
        "Counterflow, added up over everyone")
    add(S, "People who first went to the lifts", m["lift_users"])
    add(S, "  of whom rode a lift down", m["rode_lift_down"], "Before the lifts were recalled")
    add(S, "  stuck in a lift", m["stuck_in_lift"])
    add(S, "Time lost at the lifts", secs(m["time_lost_at_lifts"]), "Added up over everyone")
    add(S, "Wheelchair / limited-mobility users", m["wheelchair_users"])
    add(S, "  carried down in an evacuation chair", m["chair_evacuations"])
    add(S, "People warned by fire wardens", m["people_warned_by_wardens"])
    if m.get("power_failure_time") is not None:
        add(S, "Lights went out at", secs(m["power_failure_time"]))

    # ---- 6. Safety margin per floor -------------------------------------
    S = "6. Safety margin per floor (ASET vs RSET)"
    add(S, "How to read this", "",
        "ASET = time until the floor became untenable. RSET = time until everyone "
        "from that floor was out. Margin = ASET - RSET: positive means people got out in time.")
    for row in m.get("aset_rset") or []:
        floor = f"Floor {row['floor']}"
        aset = (f"{secs(row['aset'])} - {row['reason']}" if row.get("aset") is not None
                else "Stayed tenable")
        rset = secs(row["rset"]) if row.get("rset") is not None else "Not everyone got out"
        if row.get("margin") is None:
            margin = "No margin - people were still on the floor"
        else:
            margin = f"{row['margin']:+.0f} s " + ("(safe)" if row["margin"] >= 0 else "(NOT safe)")
        add(S, f"{floor}: people who started there", row["people"])
        add(S, f"{floor}: ASET (available time)", aset)
        add(S, f"{floor}: RSET (time needed)", rset)
        add(S, f"{floor}: margin", margin)
        add(S, f"{floor}: still on the floor at ASET", row["still_on_floor_at_aset"],
            "People exposed to untenable conditions")

    # ---- 7a. Earthquake -------------------------------------------------
    if quake:
        S = "7. The earthquake"
        add(S, "Intensity", f"PEIS {PEIS.get(m['eq_peis'], m['eq_peis'])}",
            "PHIVOLCS Earthquake Intensity Scale")
        add(S, "Ground shaking (PGA)", f"{m['eq_pga_g']:.2f} g",
            "From PEIS via MMI (Worden et al. 2012)")
        add(S, "Shaking on the top floor", f"{m['eq_top_floor_g']:.2f} g",
            "Floor amplification 1 + 2z/h (ASCE 7)")
        add(S, "Shaking stopped at", secs(m["eq_shaking_end"]), "Evacuation starts then")
        add(S, "Aftershocks felt", m["eq_aftershocks"])
        add(S, "People who took cover", m["took_cover"], "Dropped, covered and held")
        add(S, "Fell during the shaking", m["fell_during_shaking"],
            "People on their feet in strong shaking")
        add(S, "Objects that fell", m["objects_fallen"], "Ceiling tiles, light fixtures, heavy debris")
        add(S, "Furniture toppled", m["furniture_toppled"], "Bookshelves and cabinets")
        add(S, "People hit by falling objects", m["people_hit_by_objects"])
        add(S, "  of whom injured", m["injured_by_objects"])
        add(S, "  hits while taking cover", m["hit_while_covered"],
            "Cover under a desk removes about 90% of the risk")
        add(S, "Trapped under debris", m["pinned_under_debris"], "Needed freeing by the rescue team")
        add(S, "Spots blocked by debris", m["spots_blocked"], "0.5 m x 0.5 m grid cells")
        add(S, "Doors jammed", m["doors_jammed"], f"{m['doors_still_jammed']} still jammed at export")
        add(S, "Stair flights destroyed", m["stair_flights_destroyed"], "PEIS IX only")
        add(S, "Trapped people freed by colleagues", m["freed_by_occupants"],
            "Self-help before the rescue team arrived")
        add(S, "Doors forced / debris cleared by occupants", m["obstructions_cleared_by_occupants"],
            "Bare hands; some jobs were too heavy and needed the rescue team")
        add(S, "Doors forced / debris cleared by rescuers", m["obstructions_cleared"])
        add(S, "Power failed at", secs(m["power_cut_time"]))
        add(S, "Fire after the earthquake", "Yes" if m["fire_after_quake"] else "No",
            f"HAZUS chance for this building: {100 * m['hazus_fire_chance']:.2f}%")

    # ---- 7. Fire -------------------------------------------------------
    if settings.get("hazard") == "Fire" or (quake and m.get("fire_after_quake")):
        S = "8. The fire" if quake else "7. The fire"
        add(S, "Area burning now", f"{m['fire_cells'] * 0.25:.0f} m2",
            f"{m['fire_cells']} grid cells of 0.5 m x 0.5 m")
        add(S, "Area burnt out", f"{m['burnt_cells'] * 0.25:.0f} m2", f"{m['burnt_cells']} grid cells")
        add(S, "Floors the fire reached", m["floors_on_fire"])
        add(S, "Rooms / corridor areas that flashed over", m["flashovers"],
            "Hot layer reached 600 C and the whole room caught fire")
        if m.get("peak_room_temp") is not None:
            add(S, "Hottest room temperature", f"{m['peak_room_temp']:.0f} C",
                "Hot gas layer, MQH correlation")
        add(S, "Sprinkler heads that opened", m["sprinkler_activations"])
        add(S, "Area put out by sprinklers", f"{m['cells_put_out_by_sprinklers'] * 0.25:.0f} m2")

    # ---- 8. Emergency response -----------------------------------------
    S = "9. Emergency response" if quake else "8. Emergency response"
    add(S, "Rescue team arrived at" if quake else "Fire brigade arrived at",
        secs(m["brigade_arrival_time"]))
    add(S, "Tactics", BRIGADE_MODE.get(m["brigade_mode"], m["brigade_mode"]))
    add(S, "Area put out by firefighters", f"{m['extinguished_cells'] * 0.25:.0f} m2")
    add(S, "Firefighters inside at export", m["firefighters_inside"])
    add(S, "Areas searched", f"{m['areas_searched']} of {m['areas_total']}")
    add(S, "Firefighting lift trips", m["firefighter_lift_trips"])
    add(S, "Ambulance arrived at", secs(m["ems_arrival_time"]))
    add(S, "Evacuees checked by paramedics", m["evacuees_checked"])
    add(S, "Patients", m["patients"])
    add(S, "Patients treated", m["patients_treated"])
    add(S, "Sent to hospital", m["sent_to_hospital"])
    add(S, "Bodies recovered", m["bodies_recovered"])
    if m.get("bodies_left_in_place"):
        add(S, "Bodies left in place for investigators", m["bodies_left_in_place"])
    add(S, "Most onlookers outside", m["peak_bystanders"])

    # ---- 9. Timeline ---------------------------------------------------
    S = "10. Timeline of events" if quake else "9. Timeline of events"
    for line in event_log:
        match = re.match(r"\s*([\d.]+)s\s+(.*)", line)
        if match:
            add(S, clock(float(match.group(1))), match.group(2))
        else:
            add(S, "", line.strip())
    return rows


# -------------------------------------------------
# TIMELINE FILE (second by second)
# -------------------------------------------------
TIMELINE_COLUMNS = [
    ("Time (s)", lambda m: f"{m['time']:.0f}"),
    ("Time (min:sec)", lambda m: clock(m["time"])),
    ("Still inside (alive)", lambda m: m["remaining"]),
    ("Not yet started leaving", lambda m: m["pre_evacuation"]),
    ("Got out on their own", lambda m: m["evacuated"] - m["rescued"]),
    ("Rescued by firefighters", lambda m: m["rescued"]),
    ("Injured but alive", lambda m: m["injured"]),
    ("Unable to move", lambda m: m["incapacitated"]),
    ("Died", lambda m: m["casualties"]),
    ("Share safe (%)", lambda m: f"{m['completion_percent']:.1f}"),
    ("Average dose (FED)", lambda m: f"{m['mean_exposure']:.3f}"),
    ("Average panic (0-1)", lambda m: f"{m['mean_panic']:.2f}"),
    ("Area burning (m2)", lambda m: f"{m['fire_cells'] * 0.25:.1f}"),
    ("Area burnt out (m2)", lambda m: f"{m['burnt_cells'] * 0.25:.1f}"),
    ("Floors on fire", lambda m: m["floors_on_fire"]),
    ("Rooms / corridor areas flashed over", lambda m: m["flashovers"]),
    ("Hottest room so far (C)", lambda m: "" if m.get("peak_room_temp") is None
     else f"{m['peak_room_temp']:.0f}"),
    ("Sprinkler heads open", lambda m: m["sprinkler_activations"]),
    ("Firefighters inside", lambda m: m["firefighters_inside"]),
    ("Area put out by firefighters (m2)", lambda m: f"{m['extinguished_cells'] * 0.25:.1f}"),
    ("Patients treated", lambda m: m["patients_treated"]),
]


# -------------------------------------------------
# WRITE ALL FILES
# -------------------------------------------------
def write_run(folder, stamp, preset, seed, settings, metrics, history, event_log):
    """Write the summary, timeline and raw files. Returns their paths."""
    os.makedirs(os.path.join(folder, "raw"), exist_ok=True)
    summary_path = os.path.join(folder, f"run_{stamp}_summary.csv")
    timeline_path = os.path.join(folder, f"run_{stamp}_timeline.csv")
    raw_path = os.path.join(folder, "raw", f"run_{stamp}_raw.csv")

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Section", "Item", "Value", "What it means"])
        last = None
        for section, item, value, meaning in summary_rows(preset, seed, settings, metrics, event_log):
            if section != last and last is not None:
                w.writerow([])                    # blank line between sections
            w.writerow([section if section != last else "", item, value, meaning])
            last = section

    columns = list(TIMELINE_COLUMNS)
    if history and "eq_shaking_now_g" in history[0]:
        columns[2:2] = [("Ground shaking (g)", lambda m: f"{m['eq_shaking_now_g']:.3f}")]
        columns += [("Objects fallen so far", lambda m: m["objects_fallen"]),
                    ("Spots blocked by debris", lambda m: m["spots_blocked"]),
                    ("Doors still jammed", lambda m: m["doors_still_jammed"])]
    with open(timeline_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([name for name, _ in columns])
        for m in history:
            w.writerow([fn(m) for _, fn in columns])

    raw = {"scenario_preset": preset, "seed": seed}
    for key, value in settings.items():
        raw[key] = "+".join(map(str, value)) if isinstance(value, (list, tuple)) else value
    raw.update(metrics)
    with open(raw_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(raw.keys()))
        w.writeheader()
        w.writerow(raw)
    return summary_path, timeline_path, raw_path