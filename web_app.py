"""
Browser version of the simulation.

Python runs the simulation (the same model, unchanged) and a small local
web server sends its state to a web page, which draws it in 3D with
Three.js and shows the dashboard with HTML/CSS.

Run from the project folder:
    python web_app.py

Your browser opens http://127.0.0.1:8765 automatically. Everything stays on
your own computer (nothing is sent to the internet). Stop with Ctrl+C.

Only the Python standard library is used for the server: no extra
packages are needed.

API (what the web page can ask the Python side; all answers are JSON):
    GET  /api/options          presets, settings, ranges, fire origins
    GET  /api/layout           building, site and city geometry (once)
    GET  /api/state?since=N    everything that moves, plus metrics
    POST /api/run      {"running": true|false}
    POST /api/reset
    POST /api/step     {"seconds": 1.0}
    POST /api/speed    {"speed": 2}
    POST /api/preset   {"name": "Fire - Lobby (Ground floor)"}
    POST /api/setting  {"key": "hazard_intensity", "value": 1.6}
    POST /api/seed     {"fixed": true, "value": 1000}
    POST /api/place_fire {"floor": 0, "x": 12, "y": 5}
    POST /api/export   -> writes results/run_<time>_summary.csv, _timeline.csv (+ raw/)
    GET  /api/frame?i=N        replay: the saved state at about N seconds
    GET  /report               printable one-page report of the current run
    GET  /api/analysis         sensitivity analysis: progress and results
    POST /api/analysis/start   {"preset": ..., "runs": N}
    POST /api/analysis/stop
    GET  /analysis/csv         sensitivity results as CSV
    GET  /analysis/svg?o=KEY   tornado chart of one outcome as SVG
"""
import csv
from simulation.readable_export import write_run
import json
import math
import random
import os
import sys
import threading
import time
import webbrowser
import zlib
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from simulation.engine import Simulation, ASSEMBLY_POINTS, TRIAGE_POINT  # noqa: E402
from simulation.scenarios import (  # noqa: E402
    PRESETS, DEFAULT_PRESET, DEFAULT_SETTINGS, SETTING_RANGES, FIRE_ORIGINS,
    SEVERITY_LEVELS, build_settings, DISASTER_MENU, DISASTER_LABELS,
)
from simulation.responders import CASUALTY_AREA, HOLDING_RECT, HOLDING_SETUP_TIME  # noqa: E402
from simulation import city as citymap  # noqa: E402

WEB_DIR = os.path.join(ROOT, "web")
HOST = "127.0.0.1"
PORT = 8765
STEP = 0.05                    # simulation sub-step (s), same as the old app
FRAME_INTERVAL = 1.0           # replay: one saved frame per simulated second
MAX_FRAMES = 3600
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
SITE_TREES = [(-10, -4), (-4, -6), (6, -6), (16, -6), (26, -6), (34, -5),
              (40, 12), (-18, 10), (-18, 26), (48, 22), (60, 22), (-26, 4)]


def hexcol(rgb):
    return "#%02x%02x%02x" % tuple(int(max(0, min(255, c))) for c in rgb)


def room_colour(name):
    if name is None:
        return (178, 183, 190)                     # corridor
    n = name.lower()
    if "stair" in n:
        return (156, 158, 162)
    if any(k in n for k in ("lobby", "cafeteria")):
        return (214, 202, 178)
    if any(k in n for k in ("meeting", "board", "training")):
        return (194, 203, 216)
    if any(k in n for k in ("restroom", "kitchen", "pantry")):
        return (198, 214, 214)
    if any(k in n for k in ("storage", "archive", "server", "print")):
        return (188, 186, 176)
    return (208, 211, 196)                         # offices, workspaces


def r2(v):
    return round(float(v), 2)


# =====================================================================
# SIMULATION CONTROLLER (runs the model in a background thread)
# =====================================================================
class Controller:
    def __init__(self):
        self.lock = threading.RLock()
        self.preset = DEFAULT_PRESET
        self.settings = build_settings(self.preset)
        # New random seed for every run by default; the seed actually used is
        # shown, so any run can be repeated exactly by fixing it.
        self.fixed_seed = False
        self.seed_value = random.randrange(1, 100000)
        self.speed = 1.0
        self.message = "Press START (or Space) to begin."
        self.sim = None
        self.layout_version = 0
        self.rebuild()
        self._last = time.perf_counter()
        threading.Thread(target=self._loop, daemon=True).start()

    # ---- building / settings -----------------------------------------
    def rebuild(self, note=None):
        if not self.fixed_seed:
            self.seed_value = random.randrange(1, 100000)
        try:
            sim = Simulation(settings=self.settings, seed=self.seed_value)
        except ValueError as exc:
            self.message = f"Not possible: {exc}"
            return False
        sim.run_after_finish = True
        with self.lock:
            self.sim = sim
            self.layout_version += 1
            self.frames = []                 # replay: (time, compressed state JSON)
            self._next_frame = 0.0
        if note:
            self.message = note
        return True

    def change(self, key, value, note=None):
        old = self.settings.get(key)
        self.settings[key] = value
        if not self.rebuild(note):
            self.settings[key] = old
            self.rebuild()
            return False
        return True

    # ---- real-time loop -----------------------------------------------
    def _loop(self):
        while True:
            now = time.perf_counter()
            real = min(0.1, now - self._last)
            self._last = now
            with self.lock:
                sim = self.sim
                if sim.running:
                    remaining = real * self.speed
                    while remaining > 1e-9:
                        step = min(STEP, remaining)
                        sim.update(step)
                        sim.update_ambient(step)
                        remaining -= step
                        self._record()
            time.sleep(1 / 60)

    def _record(self):
        """Save a replay frame every FRAME_INTERVAL simulated seconds."""
        sim = self.sim
        if sim.elapsed + 1e-9 < self._next_frame or len(self.frames) >= MAX_FRAMES:
            return
        data = state_payload(self, 10 ** 9)
        data.pop("detail", None)
        data["message"] = ""
        blob = zlib.compress(json.dumps(data, separators=(",", ":")).encode("utf-8"), 6)
        self.frames.append((round(sim.elapsed, 1), blob))
        self._next_frame = (math.floor(sim.elapsed / FRAME_INTERVAL + 1e-9) + 1) * FRAME_INTERVAL

    def frame(self, i):
        with self.lock:
            if not self.frames:
                return None
            i = max(0, min(int(i), len(self.frames) - 1))
            data = json.loads(zlib.decompress(self.frames[i][1]))
            data.update({"replay": 1, "frame": i, "frames": len(self.frames),
                         "running": False, "detail": None,
                         "layout_version": self.layout_version})
            return data

    def step(self, seconds):
        with self.lock:
            sim = self.sim
            was = sim.running
            sim.running = True
            remaining = seconds
            while remaining > 1e-9:
                step = min(STEP, remaining)
                sim.update(step)
                remaining -= step
                self._record()
            sim.running = was

    # ---- export --------------------------------------------------------
    def export(self):
        """Write a readable summary, a second-by-second timeline and the raw
        one-row file (see simulation/readable_export.py)."""
        stamp = time.strftime("%Y%m%d_%H%M%S")
        with self.lock:
            sim = self.sim
            paths = write_run("results", stamp, self.preset,
                              sim.seed if sim.seed is not None else "random",
                              sim.settings, sim.metrics(), sim.history_detail, sim.event_log)
        return paths


# =====================================================================
# DATA FOR THE WEB PAGE
# =====================================================================
def options_payload(ctl):
    return {
        "presets": [{"name": n, "description": p["description"]} for n, p in PRESETS.items()],
        "disasters": [{"name": d, "label": DISASTER_LABELS[d],
                       "groups": [{"label": g, "presets": names} for g, names in groups]}
                      for d, groups in DISASTER_MENU],
        "defaults": DEFAULT_SETTINGS,
        "ranges": {k: list(v) for k, v in SETTING_RANGES.items()},
        "origins": [{"key": k, "label": v["label"]} for k, v in FIRE_ORIGINS.items()],
        "severity": {k: v["hazard_intensity"] for k, v in SEVERITY_LEVELS.items()},
        "speeds": SPEEDS,
    }


def controller_payload(ctl):
    s = dict(ctl.settings)
    if not isinstance(s["fire_origin"], str):
        s["fire_origin"] = list(s["fire_origin"])
    return {"preset": ctl.preset, "settings": s, "fixed_seed": ctl.fixed_seed,
            "seed_value": ctl.seed_value, "speed": ctl.speed, "message": ctl.message,
            "layout_version": ctl.layout_version}


def layout_payload(sim):
    env = sim.environment
    W, H, F = env.width, env.height, env.floors

    # Walls merged into runs along x.
    walls = []
    for f in range(F):
        for y in range(H):
            x = 0
            while x < W:
                if (f, x, y) not in env.walls:
                    x += 1
                    continue
                x0 = x
                while x + 1 < W and (f, x + 1, y) in env.walls:
                    x += 1
                walls.append([f, x0, x, y])
                x += 1

    # Floor rectangles by room colour.
    floors = []
    for f in range(F):
        colour = {}
        for y in range(H):
            for x in range(W):
                cell = (f, x, y)
                if cell in env.walls or cell in env.voids:
                    continue
                colour[(x, y)] = room_colour(env.room_at(cell))
        used = set()
        for y in range(H):
            for x in range(W):
                if (x, y) not in colour or (x, y) in used:
                    continue
                c = colour[(x, y)]
                w = 1
                while (x + w, y) in colour and (x + w, y) not in used and colour[(x + w, y)] == c:
                    w += 1
                h = 1
                while all((x + i, y + h) in colour and (x + i, y + h) not in used
                          and colour[(x + i, y + h)] == c for i in range(w)):
                    h += 1
                for i in range(w):
                    for j in range(h):
                        used.add((x + i, y + j))
                floors.append([f, x - 0.5, x + w - 0.5, y - 0.5, y + h - 0.5, hexcol(c)])

    # Stair steps (3 per flight cell): [f, x0, x1, y0, y1, top_fraction_of_floor]
    steps = []
    for cell in env.stair_flights:
        f, x, y = cell
        e = env.stair_elevation[cell]
        n_cells = 4.0
        rising_east = env.stair_elevation.get((f, x + 1, y), -1) > e or \
            env.stair_elevation.get((f, x - 1, y), 2) < e
        for k in range(3):
            frac = (e - 0.5 / n_cells) + (k + 1) / (3 * n_cells)
            if rising_east:
                sx0, sx1 = x - 0.5 + k / 3.0, x - 0.5 + (k + 1) / 3.0
            else:
                sx0, sx1 = x + 0.5 - (k + 1) / 3.0, x + 0.5 - k / 3.0
            steps.append([f, r2(sx0), r2(sx1), y - 0.5, y + 0.5, r2(frac)])

    rooms = []
    for (f, name), (x0, y0, x1, y1) in env.rooms.items():
        if "stair" in name.lower():
            continue
        rooms.append([f, (x0 + x1) / 2.0, (y0 + y1) / 2.0, name])

    site = {
        "forecourts": [[-10, -0.5, 7, 19], [W - 0.5, W + 9, 7, 19],
                       [-9, -5, 19, 27.5], [34, 38, 19, 27.5]],
        "assembly": [list(p) for p in ASSEMBLY_POINTS.values()],
        "triage": list(TRIAGE_POINT),
        "triage_rect": [-17.5, -8.5, 12.0, 18.0],
        "casualty_rect": list(HOLDING_RECT),
        "casualty": list(CASUALTY_AREA),
        "trees": SITE_TREES,
    }

    c = citymap
    city = {
        "bounds": [c.X_MIN, c.X_MAX, c.Y_MIN, c.Y_MAX],
        "main_street": list(c.MAIN_STREET), "north_street": list(c.NORTH_STREET),
        "west_avenue": list(c.WEST_AVENUE), "east_avenue": list(c.EAST_AVENUE),
        "sidewalk": c.SIDEWALK, "cordon": list(c.CORDON),
        "closure": [c.CLOSURE_WEST_X, c.CLOSURE_EAST_X],
        "park": list(c.park_area()),
        "buildings": [[x0, x1, y0, y1, h, hexcol(col)]
                      for x0, x1, y0, y1, h, col in sim.city.buildings],
        "trees": [list(t) for t in sim.city.trees],
        "parked": [[x, y, hx, hy, hexcol(col)] for (x, y), (hx, hy), col in sim.city.parked],
    }

    return {
        "width": W, "height": H, "floors": F,
        "walls": walls, "floor_rects": floors, "steps": steps,
        "voids": [list(v) for v in env.voids],
        "furniture": [[f, x, y, kind] for (f, x, y), kind in env.furniture.items()],
        "exits": [list(e) for e in env.exits],
        "blocked": list(getattr(env, "blocked", [])),
        "stair_cores": [{"name": core["name"], "west_x": core["west_x"],
                         "east_x": core["east_x"]} for core in env.stair_cores],
        "rooms": rooms, "site": site, "city": city,
        # Room boxes (inner cells) - used only for decoration in the 3D view.
        "room_boxes": [[f, x0, y0, x1, y1, name] for (f, name), (x0, y0, x1, y1) in env.rooms.items()
                       if "stair" not in name.lower()],
        "elevators": [{"floor": e["floor"], "doors": [list(d) for d in e["doors"]]}
                      for e in getattr(env, "elevators", [])],
    }


def elevation(env, agent):
    """Continuous height (in floors) of a moving agent, incl. on stairs."""
    cell = agent.cell
    e_cell = env.elevation(cell)
    if not agent.path:
        return e_cell
    nxt = tuple(agent.path[0])
    e_next = env.elevation(nxt)
    if e_next == e_cell:
        return e_cell
    d_total = math.hypot(nxt[1] - cell[1], nxt[2] - cell[2])
    if d_total < 1e-6:
        return e_cell
    d_left = math.hypot(nxt[1] - agent.position[1], nxt[2] - agent.position[2])
    t = max(0.0, min(1.0, 1.0 - d_left / d_total))
    return e_cell + (e_next - e_cell) * t


def layer_of(agent, elev):
    layer = int(math.floor(elev + 1e-6))
    if agent.position[0] != round(agent.position[0]):
        layer = int(math.floor(agent.position[0] + 1e-6))
    return layer


def detail_payload(sim, sel):
    """Details of one clicked person (for the follow camera card)."""
    if not sel or len(sel) < 2:
        return None
    kind, ident = sel[0], sel[1:]
    try:
        ident = int(ident)
    except ValueError:
        return None
    if kind == "o":
        a = next((a for a in sim.agents if a.id == ident), None)
        if a is None:
            return None
        threshold = a.susceptibility
        rows = [
            ["Role", "Fire warden" if a.warden else
             ("Wheelchair user" if a.mobility_impaired else
              "Visitor (knows only the main entrance)" if a.visitor and not a.knows_building else
              "Visitor (shown the way)" if a.visitor else "Office worker")],
            ["Doing", a.state],
            ["Floor", "outside" if a.evacuated or a.recovered else f"{a.cell[0] + 1}"],
            ["Panic", f"{a.panic:.2f}"],
            ["Dose (smoke + heat)", f"{a.dose / threshold * 100:.0f} % of collapse level"
             + (f" ({a.heat_dose / max(a.dose, 1e-9) * 100:.0f} % from heat)" if a.heat_dose > 0.005 else "")],
            ["Air temperature", f"{a.local_temp:.0f} C (highest {a.peak_temp:.0f} C)"],
            ["Smoke layer", "clear" if a.local_smoke < 0.02 else
             f"down to {a.interface_m:.1f} m - head {'IN the smoke' if a.in_layer else 'below it'}"],
            ["Can see exit signs", "yes (clear air)" if a.visibility >= 30 else f"up to {a.visibility:.0f} m"],
            ["Time in smoke", f"{a.time_in_smoke:.0f} s"],
            ["Walking speed", f"{a.walk_speed * 0.5:.2f} m/s"],
            ["Reaction time", f"{a.reaction_delay:.0f} s"],
            ["Exit chosen", a.exit_choice or "-"],
        ]
        if a.sheltering:
            rows.append(["Sheltering", "door closed, waiting for rescue"])
        if sim.scenario == "Earthquake":
            cover = {"table": "under a desk / table (90 % protection)",
                     "wall": "crouched by a wall (50 %)",
                     "stairs": "crouched on the stairs, holding the rail (30 %)"}
            rows.insert(2, ["Drop, cover, hold",
                            (cover.get(a.cover_kind, "-") if a.covering else
                             f"took cover for {a.cover_time:.0f} s" if a.cover_time > 0 else
                             "did not take cover" if not a.dch else "-")])
            hurt = {0: "none", 1: "minor", 2: "serious", 3: "fatal"}[a.trauma]
            if a.trauma or a.fell:
                rows.insert(3, ["Injury", f"{hurt}" + (" - fell in the shaking" if a.shake_fall else "")
                                + (" - PINNED under debris" if a.pinned else "")])
        if getattr(a, "in_lift", None) is not None:
            rows.append(["Lift", "STUCK between floors - waiting for firefighters"
                         if a.in_lift.stuck else f"riding down (car at floor {a.in_lift.pos + 1:.1f})"])
        elif a.rode_lift:
            rows.append(["Lift", "rode a lift down before the recall"])
        elif a.elevator_phase is not None:
            rows.append(["At the lifts", f"waited {a.used_elevator_time:.0f} s"])
        if a.group:
            mates = ", ".join(f"#{m.id}" for m in a.group if m is not a)
            note = " (went on alone)" if a.left_group else ""
            rows.append(["Group", f"with {mates}{note}"])
            if a.group_wait > 0:
                rows.append(["Waited for group", f"{a.group_wait:.0f} s"])
        if a.in_chair:
            helper = a.carried_by
            who = "fire warden" if getattr(helper, "warden", False) else "firefighters"
            rows.append(["Evacuation chair", f"being taken down by the {who}"])
        elif a.assisted_out:
            rows.append(["Evacuation chair", "brought out by the fire warden"])
        elif a.chair_helper is not None:
            rows.append(["Evacuation chair", f"warden #{a.chair_helper.id} is coming"])
        if a.counterflow_time > 0:
            rows.append(["Slowed by firefighters on stairs", f"{a.counterflow_time:.0f} s"])
        if a.warden:
            rows.append(["People warned", str(a.people_warned)])
            if a.people_assisted:
                rows.append(["Brought down in chair", str(a.people_assisted)])
        elif a.warned:
            rows.append(["Warned by warden", "yes"])
        health = ("dead" if a.casualty else "cannot move" if a.incapacitated
                  else "injured" if a.injured else "unhurt")
        rows.append(["Health", health])
        if a.evacuation_time is not None:
            rows.append(["Got out at", f"{a.evacuation_time:.0f} s" +
                         (" (rescued)" if a.rescued else "")])
        if a.triage:
            rows.append(["Triage", f"{a.triage} - {a.treatment_state or ''}"])
        if a.hospital:
            rows.append(["Hospital", "taken by ambulance"])
        title = ("Fire warden" if a.warden else "Occupant") + f" #{a.id}"
        return {"title": title, "rows": rows}
    if kind == "f" and sim.brigade is not None:
        ff = next((f for f in sim.brigade.firefighters if f.id == ident), None)
        if ff is None:
            return None
        role = {"attack": "Hose crew", "search": "Search & rescue", "command": "Incident commander",
                "pump": "Pump operator"}.get(ff.role, ff.role)
        rows = [["Role", role], ["Doing", ff.state],
                ["Where", f"inside, floor {ff.cell[0] + 1}" if ff.inside else "outside"],
                ["Cells put out", str(ff.extinguished)],
                ["People rescued", str(getattr(ff, "rescues", 0))],
                ["Bodies recovered", str(getattr(ff, "recoveries", 0))]]
        if ff.task:
            rows.append(["Task", ff.task[0]])
        if ff.lift_rides:
            rows.append(["Firefighting lift", f"{ff.lift_rides} ride(s)"])
        if ff.counterflow_time > 0:
            rows.append(["Slowed by people on stairs", f"{ff.counterflow_time:.0f} s"])
        return {"title": f"Firefighter #{ff.id}", "rows": rows}
    if kind == "m" and sim.ems is not None:
        pm = next((p for p in sim.ems.paramedics if p.id == ident), None)
        if pm is None:
            return None
        rows = [["Doing", pm.state],
                ["Patient", f"#{pm.patient.id}" if pm.patient is not None else "-"],
                ["Evacuees checked", str(pm.checked)]]
        return {"title": f"Paramedic #{pm.id}", "rows": rows}
    return None


def state_payload(ctl, since, sel=None):
    sim = ctl.sim
    env = sim.environment
    hz = sim.hazard
    out = {"t": r2(sim.elapsed), "running": sim.running, "finished": sim.finished,
           "speed": ctl.speed, "message": ctl.message, "layout_version": ctl.layout_version,
           "preset": ctl.preset, "scenario": sim.scenario,
           "event": getattr(hz, "event", ""), "brigade_status": sim.brigade_status,
           "ems_status": sim.ems_status}

    # ---- occupants -----------------------------------------------------
    people = []
    leave_bodies = int(sim.settings.get("leave_bodies", 0))
    found = sim.brigade.found if sim.brigade is not None else None
    for a in sim.agents:
        if a.evacuated or a.recovered:
            if a.outside_pos is None or getattr(a, "hospital", False) \
                    or getattr(a, "on_stretcher", False):
                continue
            pos = a.outside_pos
            moving = a.outside_goal is not None and math.hypot(
                a.outside_goal[0] - pos[0], a.outside_goal[1] - pos[1]) > 0.1
            state = getattr(a, "treatment_state", None)
            tag = getattr(a, "triage", None)
            lying = (tag == "RED" and state not in (None, "discharged")) or \
                state in ("at exit", "pickup")
            people.append({
                "id": a.id, "out": 1, "x": r2(pos[0]), "y": r2(pos[1]), "w": 1 if a.warden else 0,
                "rec": 1 if a.recovered else 0, "res": 1 if a.rescued else 0,
                "mv": 1 if moving else 0, "tag": tag, "ly": 1 if lying else 0,
                "cv": 1 if getattr(a, "outside_cover", False) and not lying else 0,
                "pat": 1 if state in ("waiting", "assigned", "awaiting transport",
                                      "at exit", "pickup") else 0})
            continue
        carrier = getattr(a, "carried_by", None)
        if carrier is not None:
            if not a.in_chair:
                continue      # drawn in the firefighter's arms
            # In an evacuation chair, pushed just ahead of the helper.
            e = elevation(env, carrier)
            people.append({
                "id": a.id, "out": 0, "x": r2(carrier.position[1]), "y": r2(carrier.position[2]),
                "e": round(e, 3), "l": layer_of(carrier, e), "p": r2(a.panic), "s": a.state,
                "inj": 1 if a.injured else 0, "inc": 0, "dead": 0, "w": 0, "cr": 0,
                "lift": 0, "ch": 1, "wc": 1, "mv": 1})
            continue
        car = getattr(a, "in_lift", None)
        if car is not None:   # inside a lift car (hidden by the car, still followable)
            people.append({
                "id": a.id, "out": 0, "x": r2(car.x), "y": 10.0, "e": round(car.pos, 3),
                "l": int(math.floor(car.pos + 1e-6)), "p": r2(a.panic), "s": a.state,
                "inj": 1 if a.injured else 0, "inc": 0, "dead": 1 if a.casualty else 0,
                "w": 1 if a.warden else 0, "cr": 0, "lift": 0, "il": 1})
            continue
        e = elevation(env, a)
        people.append({
            "id": a.id, "out": 0, "x": r2(a.position[1]), "y": r2(a.position[2]),
            "e": round(e, 3), "l": layer_of(a, e), "p": r2(a.panic), "s": a.state,
            "inj": 1 if a.injured else 0, "inc": 1 if a.incapacitated else 0,
            "dead": 1 if a.casualty else 0, "w": 1 if a.warden else 0,
            "cr": 1 if a.crawling else 0,
            "cv": {"table": 1, "wall": 2, "stairs": 3}.get(a.cover_kind, 2) if a.covering else 0,
            "pin": 1 if getattr(a, "pinned", False) else 0,
            "fp": (round(min(1.0, a.free_task[2] / a.free_task[0]) if a.free_task[1]
                         else min(0.95, a.free_task[2] / (60.0 if a.free_task[3] == 1 else 90.0)), 2)
                   if getattr(a, "pinned", False) and a.free_task and a.helpers else -1),
            "lift": 1 if a.elevator_phase == "waiting" else 0,
            "wc": 1 if a.mobility_impaired and not a.incapacitated and not a.casualty else 0,
            "g": a.group_id if a.group and not a.left_group else 0,
            "vis": 1 if a.visitor else 0,
            "gw": 1 if a.waiting_for_group and a.state == "Waiting for group" else 0,
            "mk": 1 if (a.casualty and leave_bodies and found is not None
                        and a.id in found) else 0})
    out["people"] = people

    # ---- site areas that are set up during the incident ---------------------
    b = sim.brigade
    holding = 0.0
    if b is not None and b.holding_started is not None:
        holding = min(1.0, (sim.elapsed - b.holding_started) / HOLDING_SETUP_TIME)
    med = getattr(sim, "ems", None)
    triage = bool(med is not None and any(pm.setup_done for pm in med.paramedics))
    out["site_state"] = {"triage": triage, "holding": round(holding, 3)}
    out["power_out"] = bool(getattr(env, "power_out", False))
    hz = sim.hazard
    out["propped"] = [list(d[0]) for d in getattr(hz, "propped", [])]
    out["windows"] = hz.window_openings() if hasattr(hz, "window_openings") else []
    out["water_on"] = bool(sim.brigade.water_on) if sim.brigade is not None else False

    # ---- lifts -----------------------------------------------------------
    lifts = getattr(sim, "lifts", None)
    if lifts is not None:
        out["lifts"] = {"mode": lifts.mode, "status": lifts.status(),
                        "recall_floor": lifts.recall_floor, "cars": lifts.snapshot()}

    # ---- fire brigade ----------------------------------------------------
    crews, trucks, hoses = [], [], []
    b = sim.brigade
    if b is not None:
        for v in b.trucks:
            if v.visible:
                rescue = getattr(b, "quake", False) and b.dispatch_reason != "fire reported" \
                    and not getattr(v, "fire_engine", False)
                trucks.append({"k": "rescue" if rescue else "truck",
                               "x": r2(v.pos[0]), "y": r2(v.pos[1]),
                               "hx": r2(v.heading[0]), "hy": r2(v.heading[1]),
                               "on": 1 if not v.arrived else 0})
        # Earthquake with no fire: a search & rescue team (rescue gear, no hoses).
        usar = 1 if getattr(b, "quake", False) and b.rescue_only and not getattr(hz, "fire", ()) else 0
        for ff in b.firefighters:
            item = {"id": ff.id, "role": ff.role, "usar": usar,
                    "s": "Waiting for water" if getattr(ff, "waiting_water", False) and ff.spraying is None
                    else ff.state,
                    "run": 1 if ff.running else 0, "in": 1 if ff.inside else 0,
                    "cv": 1 if getattr(ff, "covering", False) else 0,
                    "carry": None, "spray": list(ff.spraying) if ff.spraying else None}
            if ff.carrying is not None:
                item["carry"] = ("chair" if ff.carrying.in_chair else
                                 "dead" if ff.carrying.casualty else "alive")
            if ff.inside and ff.in_lift is not None:
                car = ff.in_lift
                item.update({"x": r2(car.x), "y": 10.0, "e": round(car.pos, 3),
                             "l": int(math.floor(car.pos + 1e-6)), "il": 1})
            elif ff.inside:
                e = elevation(env, ff)
                item.update({"x": r2(ff.position[1]), "y": r2(ff.position[2]),
                             "e": round(e, 3), "l": layer_of(ff, e)})
            else:
                item.update({"x": r2(ff.outside_pos[0]), "y": r2(ff.outside_pos[1])})
            crews.append(item)
            # Hose line on the ground: truck -> firefighter (or -> door -> inside).
            if (ff.role in ("attack",) and not usar) or ff.spraying is not None:
                if ff.done or ff.outside_purpose == "return" or ff.state == "Back at truck":
                    continue
                pts = [list(ff.truck.pos)]
                if not ff.inside:
                    pts.append(list(ff.outside_pos))
                elif ff.entry_exit is not None:
                    ex, ey = ff.entry_exit[1], ff.entry_exit[2]
                    pts.append([ex + (-1.6 if ex == 0 else 1.6), ey])
                    pts.append([ex, ey])
                    if ff.cell[0] == 0 and ff.on_level_cell():
                        pts.append([ff.position[1], ff.position[2]])
                hoses.append([[r2(p[0]), r2(p[1])] for p in pts])
    out["crews"], out["hoses"] = crews, hoses
    ladder = None
    if b is not None and b.ladder is not None and b.ladder.vehicle.visible:
        L = b.ladder
        v = L.vehicle
        ladder = {"x": r2(v.pos[0]), "y": r2(v.pos[1]), "hx": r2(v.heading[0]),
                  "hy": r2(v.heading[1]), "phase": L.phase, "status": L.status(),
                  "ext": round(L.ext, 3), "climber": None if L.climber is None else round(L.climber, 3),
                  "victim": None if L.victim_u is None else round(L.victim_u, 3),
                  "window": list(L.window) if L.window else None,
                  "moving": 1 if L.phase in ("en route", "moving") else 0,
                  "on": 1 if L.phase == "en route" else 0, "rescues": L.rescues}
    out["ladder"] = ladder

    # ---- EMS -------------------------------------------------------------
    medics, vehicles = [], list(trucks)
    ems = sim.ems
    if ems is not None:
        for v in ems.vehicles:
            vehicles.append({"k": "ambulance", "x": r2(v.pos[0]), "y": r2(v.pos[1]),
                             "hx": r2(v.heading[0]), "hy": r2(v.heading[1]),
                             "on": 1 if not v.arrived else 0})
        for pm in ems.paramedics:
            if pm.on_board:
                continue
            carrying = pm.state in ("Stretcher", "Carrying in") and pm.patient is not None
            medics.append({"id": pm.id, "x": r2(pm.pos[0]), "y": r2(pm.pos[1]),
                           "s": pm.state, "str": 1 if carrying else 0,
                           "cv": 1 if getattr(pm, "covering", False) else 0,
                           "tag": getattr(pm.patient, "triage", None) if carrying else None})
    out["medics"], out["vehicles"] = medics, vehicles

    # ---- fire, smoke, damage -------------------------------------------------
    fire = getattr(hz, "fire", ())
    out["fire"] = [c for cell in fire for c in cell]
    wet = set(getattr(hz, "extinguished", set())) | set(getattr(hz, "sprinkler_out", set()))
    burnt = []
    for cell in getattr(hz, "burnt", ()):
        burnt.extend((cell[0], cell[1], cell[2], 1 if cell in wet else 0))
    out["burnt"] = burnt
    smoke = []
    for (f, x, y), v in getattr(hz, "smoke", {}).items():
        if v >= 0.05:
            smoke.extend((f, x, y, int(min(1.0, v) * 100)))
    out["smoke"] = smoke
    now = getattr(hz, "elapsed", 0.0)
    steam = []
    for (f, x, y), t0 in getattr(hz, "extinguish_time", {}).items():
        if now - t0 < 12.0:
            steam.extend((f, x, y, round(now - t0, 1)))
    out["steam"] = steam
    out["furniture"] = [[f, x, y, s] for (f, x, y), s in env.furniture_state.items()
                        if s != "intact"]
    if hasattr(hz, "pfa"):
        level, shock = hz.ground_level()
        kinds = {"tiles": 0, "rubble": 1, "blocked": 2}
        out["quake"] = {
            "phase": hz.phase, "g": round(level, 3), "peis": hz.peis,
            "after": 1 if shock is not None and shock[4] == "aftershock" else 0,
            "pfa": [round(level * a, 3) for a in hz.amp],
            # objects that came down in the last 1.2 s (falling animation)
            "falling": [l for l in hz.landed if now - l[4] < 1.2],
            "debris": [v for (f, x, y), k in hz.debris.items() for v in (f, x, y, kinds[k])],
            "jammed": [v for c in sorted(hz.jammed) for v in c],
            # progress of occupants forcing a door: [f, x, y, share done, stage]
            "work": [[c[0], c[1], c[2], round(min(1.0, t[2] / t[0]), 2) if t[1] else
                      round(min(0.95, t[2] / (60.0 if t[3] == 1 else 90.0)), 2), t[3]]
                     for c, t in hz.civ_tasks.items() if c in hz.jammed and t[2] > 0],
            "warning": 1 if hz.phase == "warning" else 0,
            "alarm": 1 if hz.quake_alarm else 0,
            "collapsed": [v for c in sorted(hz.collapsed)
                          for v in (c[0], c[1], c[2], round(env.elevation(c), 3))],
            "toppled": [[a[0], a[1], a[2], b[1], b[2]] for a, b, _ in hz.toppled
                        if any(l[0] == b[0] and l[1] == b[1] and l[2] == b[2] for l in hz.landed)],
        }
    out["sprinklers"] = [c for cell in getattr(hz, "sprinkler_heads", []) for c in cell]
    out["heads_all"] = [c for cell in getattr(hz, "all_sprinkler_heads", []) for c in cell]
    closed = getattr(hz, "closed_door", None)
    out["doors"] = [int(v) for cell in (zip(*closed.nonzero()) if closed is not None else [])
                    for v in cell]
    alarm_time = float(sim.settings.get("alarm_delay", 0.0))
    if sim.scenario == "Earthquake":
        alarm_time = hz.alarm_time          # earthquake alarm, then the evacuation alarm
    fire_left = bool(getattr(hz, "fire", ()))
    out["alarm"] = sim.elapsed >= alarm_time and (sim.remaining > 0 or fire_left)
    out["detail"] = detail_payload(sim, sel)
    if sim.scenario == "Earthquake":
        roman = {5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX"}[hz.peis]
        out["origin_text"] = f"Earthquake: PEIS {roman}, {hz.pga:.2f} g"
        if hz.ignited:
            o = hz.origin
            out["origin_text"] += f" - fire in {env.room_at(o) or 'corridor'}, floor {o[0] + 1}"
    elif sim.scenario == "Fire":
        o = hz.origin
        out["origin_text"] = (f"Fire started: {env.room_at(o) or 'corridor'}, "
                              f"floor {o[0] + 1}")
    else:
        out["origin_text"] = ""

    # ---- city ---------------------------------------------------------------
    life = sim.city
    out["cars"] = [[r2(c.pos[0]), r2(c.pos[1]), r2(c.heading[0]), r2(c.heading[1]),
                    hexcol(c.colour)] for c in life.cars]
    # quake: 0 normal, 1 crouched covering head, 2 running
    out["peds"] = [[p.id, r2(p.pos[0]), r2(p.pos[1]),
                    1 if p.state in ("watching", "gathered") else 0, hexcol(p.colour),
                    1 if p.phone else 0, 1 if p.moving else 0,
                    1 if p.quake == "cover" else 2 if p.quake in ("run", "panic")
                    else 3 if p.quake == "freeze" or (p.quake == "react" and not p.moving) else 0]
                   for p in life.pedestrians]
    out["road_closed"] = life.road_closed

    # ---- numbers --------------------------------------------------------------
    m = sim.metrics()
    out["metrics"] = m
    out["kpi"] = {"inside": sim.remaining, "evacuated": sim.evacuated - sim.rescued,
                  "rescued": sim.rescued, "injured": sim.injured,
                  "cannot_move": sim.incapacitated + sim.awaiting_rescue,
                  "dead": sim.casualties}
    if ems is not None and not getattr(ems, "dispatched", True):
        out["ems_text"] = "not called"
    elif ems is not None:
        out["ems_text"] = (f"arrive in {ems.arrival_time - sim.elapsed:.0f} s"
                           if sim.elapsed < ems.arrival_time
                           else f"{ems.treated} treated, {ems.to_hospital} to hospital")
    else:
        out["ems_text"] = "none"
    out["log"] = sim.event_log[-14:]
    hist = sim.history_detail
    out["history_len"] = len(hist)
    since = max(0, min(since, len(hist)))
    out["history"] = [[h["time"], h["evacuated"], h["remaining"], h["casualties"]]
                      for h in hist[since:]]
    out["history_from"] = since
    out["total"] = len(sim.agents)
    out["frames"] = len(getattr(ctl, "frames", ()))
    return out


# =====================================================================
# SENSITIVITY ANALYSIS (background job; see simulation/analysis.py)
# =====================================================================
from simulation import analysis as sens  # noqa: E402


class AnalysisJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread = None
        self.state = {"status": "idle", "done": 0, "total": 0, "baseline": None,
                      "runs": 0, "summary": None, "rows": [], "message": "", "started": None}
        self._stop = False

    def start(self, preset, runs, agents):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return False
            base, jobs = sens.plan(preset, {"agent_count": agents})
            self._stop = False
            self.state = {"status": "running", "done": 0, "total": len(jobs) * runs,
                          "baseline": preset, "runs": runs, "summary": None, "rows": [],
                          "message": "", "started": time.time(), "jobs": jobs}
            self.thread = threading.Thread(target=self._work, args=(jobs, runs), daemon=True)
            self.thread.start()
            return True

    def stop(self):
        self._stop = True

    def _work(self, jobs, runs):
        rows = []
        try:
            for key, label, level, settings in jobs:
                for rep in range(runs):
                    if self._stop:
                        raise InterruptedError
                    row = sens.run_one(settings, sens.BASE_SEED + rep, should_stop=lambda: self._stop)
                    if self._stop:
                        raise InterruptedError
                    row.update({"factor": key, "factor_label": label, "level": level})
                    rows.append(row)
                    with self.lock:
                        self.state["done"] = len(rows)
                        self.state["message"] = f"{label}: {level}, run {rep + 1}/{runs}"
            summary = sens.summarise(rows, jobs)
            with self.lock:
                self.state.update({"status": "done", "summary": summary, "rows": rows,
                                   "message": "Finished"})
        except InterruptedError:
            with self.lock:
                self.state.update({"status": "stopped", "message": "Stopped"})
        except Exception as exc:            # report, don't kill the server
            with self.lock:
                self.state.update({"status": "error", "message": f"Error: {exc}"})

    def public(self):
        with self.lock:
            st = {k: v for k, v in self.state.items() if k not in ("rows", "jobs")}
            if st["started"] and st["done"]:
                elapsed = time.time() - st["started"]
                st["eta"] = round(elapsed / st["done"] * (st["total"] - st["done"]))
            st["outcomes"] = [{"key": o, "label": l} for o, l, _ in sens.OUTCOMES]
            jobs = self.state.get("jobs") or []
            flist = sens.factors_for(jobs[0][3]) if jobs else sens.FACTORS
            st["factors"] = [{"key": k, "label": l} for k, l, _ in flist]
            return st

    def csv_text(self):
        import io
        with self.lock:
            summary = self.state.get("summary")
        if not summary:
            return "no results yet\n"
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["factor", "level", "runs"] + [f"{o}_{k}" for o, _, _ in sens.OUTCOMES
                                                  for k in ("mean", "ci95")])
        for e in summary["settings"]:
            w.writerow([e["factor_label"], e["level"], e["runs"]] +
                       [v for o, _, _ in sens.OUTCOMES for v in (e[o]["mean"], e[o]["ci"])])
        return buf.getvalue()


ANALYSIS = AnalysisJob()


# =====================================================================
# ONE-CLICK REPORT (printable HTML page for the current run)
# =====================================================================
SETTING_LABELS = {
    "hazard": "Scenario type", "agent_count": "Occupants", "walking_speed": "Walking speed (x)",
    "hazard_intensity": "Fire strength (x)", "fire_spread": "Fire spread speed (x)",
    "smoke_amount": "Smoke amount (x)", "fire_origin": "Fire origin",
    "alarm_delay": "Alarm delay (s)", "pre_movement_median": "Reaction time, median (s)",
    "panic_sensitivity": "Panic sensitivity (x)", "blocked": "Unavailable routes",
    "firefighters": "Firefighters", "response_time": "Brigade response time, median (s)",
    "response_variability": "Arrival-time variability", "ambulances": "Ambulances",
    "ems_delay": "Ambulance after 1st fire truck (s)",
    "mobility_impaired": "Wheelchair users (share)", "elevator_users": "Head for the lifts first (share)",
    "fire_wardens": "Fire wardens", "sprinklers": "Sprinklers", "ladder_truck": "Aerial ladder truck",
    "trapped_room": "People placed in a room", "trapped_max": "Late reactors who may be cut off (max)",
    "groups": "In groups (share)", "power_failure": "Night power failure",
    "ff_lift": "Firefighter lift (Phase II)", "leave_bodies": "Deceased left in place",
}
RESULT_LABELS = [
    ("total", "Occupants"), ("evacuated", "Got out (incl. rescued)"), ("rescued", "Rescued by firefighters"),
    ("casualties", "Deaths"), ("injured", "Injured"), ("falls", "Falls"),
    ("average_evacuation_time", "Mean evacuation time (s)"),
    ("total_evacuation_time", "Last person out (s)"),
    ("mean_exposure", "Mean smoke dose (FED)"), ("peak_density_per_m2", "Peak crowd density (people/m²)"),
    ("brigade_arrival_time", "Fire brigade arrival (s)"), ("ems_arrival_time", "Ambulance arrival (s)"),
    ("floors_on_fire", "Floors the fire reached"), ("burnt_cells", "Burnt area (cells)"),
    ("ladder_rescues", "Ladder rescues"), ("sprinkler_activations", "Sprinkler zones activated"),
    ("people_warned_by_wardens", "People warned by wardens"),
    ("lift_users", "Went to the lifts"), ("rode_lift_down", "Rode a lift down"),
    ("stuck_in_lift", "Stuck in a lift"), ("time_lost_at_lifts", "Time lost at the lifts (s)"),
    ("people_in_groups", "People in groups"), ("time_waiting_for_group", "Time waiting for group (s)"),
    ("left_group_behind", "Went on without their group"),
    ("time_slowed_by_counterflow", "Time slowed by firefighters on stairs (s)"),
    ("wheelchair_users", "Wheelchair users"), ("chair_evacuations", "Brought down in an evacuation chair by a warden"),
    ("firefighter_lift_trips", "Firefighting lift trips"), ("power_failure_time", "Power failure at (s)"),
    ("started_behind_fire", "Started where the fire could cut them off"),
    ("sheltered_in_place", "Sheltered in place"), ("patients_treated", "Patients treated"),
    ("sent_to_hospital", "Sent to hospital"), ("bodies_recovered", "Bodies recovered"),
    ("bodies_left_in_place", "Deceased left in place"), ("peak_bystanders", "Peak bystanders"),
    ("flashovers", "Rooms that reached flashover"), ("peak_room_temp", "Hottest room layer (C)"),
]


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".")
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v) if v else "none"
    return str(v)


def _svg_chart(rows, series, title, height=220):
    """Simple line chart (SVG) of history rows: series = [(key, label, colour)]."""
    W, H, L, B = 760, height, 48, 28
    if len(rows) < 2:
        return f"<p><i>{escape(title)}: not enough data yet (run the simulation first).</i></p>"
    t_max = max(10.0, rows[-1]["time"])
    v_max = max(1, max(max(r.get(k) or 0 for r in rows) for k, _, _ in series))
    X = lambda t: L + (W - L - 10) * t / t_max
    Y = lambda v: 10 + (H - B - 10) * (1 - v / v_max)
    parts = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{escape(title)}">']
    for i in range(5):
        v = v_max * i / 4
        y = Y(v)
        parts.append(f'<line x1="{L}" x2="{W - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                     f'<text x="{L - 6}" y="{y + 4:.1f}" text-anchor="end">{v:.0f}</text>')
    for i in range(6):
        t = t_max * i / 5
        parts.append(f'<text x="{X(t):.1f}" y="{H - 8}" text-anchor="middle">{int(t)} s</text>')
    for key, label, colour in series:
        pts = " ".join(f"{X(r['time']):.1f},{Y(r.get(key) or 0):.1f}" for r in rows)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2.2"/>')
    parts.append("</svg>")
    legend = "".join(f'<span><i style="background:{c}"></i>{escape(lbl)}</span>'
                     for _, lbl, c in series)
    return f'<h3>{escape(title)}</h3><div class="legend">{legend}</div>' + "".join(parts)


def report_html(ctl):
    sim = ctl.sim
    m = sim.metrics()
    rows = sim.history_detail
    stamp = time.strftime("%Y-%m-%d %H:%M")
    origin = ""
    if sim.scenario == "Fire":
        o = sim.hazard.origin
        origin = f"{sim.environment.room_at(o) or 'corridor'}, floor {o[0] + 1}"
    preset = PRESETS.get(ctl.preset, {})
    state = ("finished" if sim.finished else "running" if sim.running else "paused")

    headline = [("Occupants", m["total"]), ("Got out", m["evacuated"]),
                ("Rescued", m["rescued"]), ("Deaths", m["casualties"]),
                ("Injured", m["injured"]),
                ("Last person out", f'{m["total_evacuation_time"]:.0f} s' if m["total_evacuation_time"] else "-")]
    cards = "".join(f'<div class="card"><b>{escape(_fmt(v))}</b><span>{escape(k)}</span></div>'
                    for k, v in headline)

    settings_rows = "".join(
        f"<tr><td>{escape(SETTING_LABELS.get(k, k))}</td><td>{escape(_fmt(v))}</td></tr>"
        for k, v in sim.settings.items())
    result_rows = "".join(
        f"<tr><td>{escape(label)}</td><td>{escape(_fmt(m.get(key)))}</td></tr>"
        for key, label in RESULT_LABELS if key in m)

    chart1 = _svg_chart(rows, [("evacuated", "Got out", "#2f9e5b"), ("remaining", "Still inside", "#3f7fd0"),
                               ("injured", "Injured", "#e09a28"), ("casualties", "Deaths", "#d23c32")],
                        "People over time")
    chart2 = _svg_chart(rows, [("fire_cells", "Burning cells", "#e0582b"),
                               ("firefighters_inside", "Firefighters inside", "#555")],
                        "Fire and firefighting over time", height=200)
    log = "".join(f"<li>{escape(line.strip())}</li>" for line in sim.event_log)

    def cell(v, unit=" s"):
        return "-" if v is None else f"{v:.0f}{unit}"
    aset_rows = "".join(
        f"<tr><td>Floor {r['floor']}</td><td>{r['people']}</td><td>{cell(r['aset'])}</td>"
        f"<td>{escape(r['reason'] or 'not reached')}</td><td>{cell(r['rset'])}</td>"
        f"<td>{cell(r['margin'])}</td><td>{r['still_on_floor_at_aset']}</td></tr>"
        for r in m.get("aset_rset", []))

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Run report - {escape(ctl.preset)} - seed {sim.seed}</title>
<style>
 body {{ font-family: system-ui, Segoe UI, Arial, sans-serif; color: #1d232b; margin: 28px auto;
        max-width: 860px; line-height: 1.45; }}
 h1 {{ font-size: 24px; margin: 0 0 4px; }} h2 {{ font-size: 18px; margin: 28px 0 8px;
        border-bottom: 2px solid #e4e7eb; padding-bottom: 4px; }} h3 {{ font-size: 15px; margin: 16px 0 4px; }}
 .sub {{ color: #5b6570; margin: 0 0 16px; }}
 .cards {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; }}
 .card {{ border: 1px solid #dfe3e8; border-radius: 8px; padding: 10px; text-align: center; }}
 .card b {{ display: block; font-size: 22px; }} .card span {{ font-size: 12px; color: #5b6570; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
 td, th {{ padding: 4px 8px; border-bottom: 1px solid #eceff2; }}
 table.aset th {{ text-align: left; font-size: 12px; color: #5b6570; }}
 table.aset td {{ text-align: left !important; }} td:last-child {{ text-align: right; font-variant-numeric: tabular-nums; }}
 .two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }}
 .chart {{ width: 100%; height: auto; }} .chart text {{ font-size: 11px; fill: #5b6570; }}
 .chart .grid {{ stroke: #eceff2; }}
 .legend {{ font-size: 12.5px; color: #3b444e; }} .legend span {{ margin-right: 14px; }}
 .legend i {{ display: inline-block; width: 12px; height: 3px; margin-right: 5px; vertical-align: middle; }}
 ol {{ font-size: 12.5px; color: #333; columns: 2; column-gap: 28px; padding-left: 20px; }}
 .note {{ background: #f5f7f9; border-radius: 8px; padding: 10px 14px; font-size: 13px; }}
 button {{ font: inherit; padding: 6px 14px; border-radius: 6px; border: 1px solid #bbb; background: #fff; cursor: pointer; }}
 @media print {{ button {{ display: none; }} body {{ margin: 0; }} h2 {{ break-after: avoid; }} }}
</style></head><body>
<button onclick="window.print()">Print / Save as PDF</button>
<h1>Fire &amp; Earthquake Evacuation Simulation - run report</h1>
<p class="sub">{escape(ctl.preset)} &middot; seed <b>{sim.seed}</b> &middot; simulated time {sim.elapsed:.0f} s ({state})
 &middot; generated {stamp}</p>
<p>{escape(preset.get("description", ""))}{(" Fire started: " + escape(origin) + ".") if origin else ""}</p>
<div class="cards">{cards}</div>

<h2>Results over time</h2>
{chart1}
{chart2}

<div class="two">
 <div><h2>Settings</h2><table>{settings_rows}</table></div>
 <div><h2>Indicators</h2><table>{result_rows}</table></div>
</div>

<h2>Safe escape time per floor (ASET vs RSET)</h2>
<table class="aset"><tr><th>Floor</th><th>People</th><th>ASET</th><th>Why untenable</th><th>RSET</th>
<th>Margin</th><th>Still on floor at ASET</th></tr>{aset_rows}</table>
<p class="note">ASET (available safe escape time): when the floor's corridors became untenable -
visibility below 10 m for a lit exit sign (more than 20 % of the corridor) or air above 60 C at head
height. RSET (required safe escape time): when the last person who started on that floor reached a
stair, another floor or the outside. A positive margin means everyone left before conditions became
untenable. "-" for ASET means the corridors stayed tenable.</p>

<h2>How to repeat this run</h2>
<p class="note">In the simulation choose the preset <b>{escape(ctl.preset)}</b>, set the settings above,
type seed <b>{sim.seed}</b> and switch to <b>Same seed every run</b>. The model uses its own random number
generators started from the seed, so the run repeats exactly. One run is one possible outcome: compare
scenarios over many seeds (run_experiments.py) before drawing conclusions.</p>

<h2>Event log</h2>
<ol>{log}</ol>

<h2>Main model assumptions</h2>
<ul class="note">
 <li>Grid model, 1 cell = 0.5 m; occupants walk 1.2 m/s on average, slower in smoke, crowds and on stairs.</li>
 <li>Harm uses a fractional effective dose (FED): smoke (toxic gases, calibrated to the model's time
     scale) plus convected heat from ISO 13571 / Purser (time to incapacitation 5&times;10<sup>7</sup>
     T<sup>-3.4</sup> min). People collapse when their dose reaches their own threshold.</li>
 <li>Each room's hot-layer temperature uses the MQH correlation (McCaffrey, Quintiere and Harkleroad,
     1981) with 250 kW/m&sup2; for burning office fuel and a ventilation limit; flashover at 600 C,
     after which the whole room burns.</li>
 <li>Reaction times are log-normal after the alarm; a direct cue (smoke, flames, a warden, a group member) shortens them.</li>
 <li>Lifts run normally until the alarm or a lobby smoke detector, then return to the recall floor (Phase I);
     fire at the shaft or a power failure stops them. Firefighters may use the firefighting lift (Phase II)
     when it is safe and quicker, never riding to a floor on fire.</li>
 <li>Groups gather before leaving and keep together (up to 30 s of waiting); firefighters and evacuees on
     the same stair slow each other (counterflow).</li>
 <li>Wheelchair users above the ground floor wait at a stair landing; wardens (after their sweep) or
     firefighters bring them down in an evacuation chair.</li>
 <li>In a night power failure only emergency lighting remains: walking is 20 % slower and disorientation
     in smoke 1.5 times more likely (assumed values).</li>
 <li>Time scales of fire growth and brigade response are compressed; results compare scenarios, they do not
     predict real times.</li>
</ul>
</body></html>"""


# =====================================================================
# HTTP SERVER
# =====================================================================
CTL = None
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".png": "image/png",
                 ".svg": "image/svg+xml", ".ico": "image/x-icon"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):            # keep the terminal quiet
        pass

    def _json(self, data, status=200):
        body = json.dumps(data, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        full = os.path.normpath(os.path.join(WEB_DIR, path.lstrip("/")))
        if not full.startswith(WEB_DIR) or not os.path.isfile(full):
            self.send_error(404)
            return
        with open(full, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPES.get(os.path.splitext(full)[1],
                                                           "application/octet-stream"))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        ctl = CTL
        if url.path == "/api/options":
            with ctl.lock:
                data = options_payload(ctl)
                data.update(controller_payload(ctl))
            return self._json(data)
        if url.path == "/api/layout":
            with ctl.lock:
                data = layout_payload(ctl.sim)
                data["layout_version"] = ctl.layout_version
            return self._json(data)
        if url.path == "/api/state":
            q = parse_qs(url.query)
            since = int(q.get("since", ["0"])[0] or 0)
            sel = q.get("sel", [None])[0]
            heat = q.get("heat", [None])[0]
            with ctl.lock:
                data = state_payload(ctl, since, sel)
                if heat in ("crowd", "dose", "temp", "deaths"):
                    cells, top = ctl.sim.heatmap(heat)
                    data["heatmap"] = {"kind": heat, "cells": cells, "top": round(top, 2)}
            return self._json(data)
        if url.path == "/api/analysis":
            return self._json(ANALYSIS.public())
        if url.path in ("/analysis/csv", "/analysis/svg"):
            if url.path.endswith("csv"):
                body, ctype = ANALYSIS.csv_text(), "text/csv; charset=utf-8"
            else:
                key = parse_qs(url.query).get("o", ["casualties"])[0]
                summary = ANALYSIS.public().get("summary")
                body = sens.tornado_svg(summary, key) if summary else "<svg xmlns='http://www.w3.org/2000/svg'/>"
                ctype = "image/svg+xml"
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            if url.path.endswith("csv"):
                self.send_header("Content-Disposition", "attachment; filename=sensitivity_summary.csv")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if url.path == "/api/frame":
            q = parse_qs(url.query)
            data = ctl.frame(int(q.get("i", ["0"])[0]))
            if data is None:                       # nothing recorded yet: live state
                with ctl.lock:
                    data = state_payload(ctl, 10 ** 9)
            return self._json(data)
        if url.path == "/report":
            with ctl.lock:
                body = report_html(ctl).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if url.path in ("/", "/index.html"):
            return self._file("index.html")
        return self._file(url.path)

    def do_POST(self):
        url = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        ctl = CTL
        ok = True
        if url.path == "/api/analysis/start":
            preset = body.get("preset") or ctl.preset
            if preset not in PRESETS:
                preset = sens.DEFAULT_BASELINE
            runs = max(2, min(50, int(body.get("runs", 10))))
            with ctl.lock:                      # pause the live run: the batch needs the CPU
                ctl.sim.running = False
                agents = int(ctl.settings.get("agent_count", 45))
            started = ANALYSIS.start(preset, runs, agents)
            return self._json({"ok": started, "analysis": ANALYSIS.public()})
        if url.path == "/api/analysis/stop":
            ANALYSIS.stop()
            return self._json({"ok": True})
        if url.path == "/api/run":
            with ctl.lock:
                ctl.sim.running = bool(body.get("running", not ctl.sim.running))
                ctl.message = "Running" if ctl.sim.running else "Paused"
        elif url.path == "/api/reset":
            ok = ctl.rebuild("Simulation reset with the current settings.")
        elif url.path == "/api/step":
            ctl.step(float(body.get("seconds", 1.0)))
            ctl.message = "Stepped forward"
        elif url.path == "/api/speed":
            ctl.speed = float(min(SPEEDS, key=lambda s: abs(s - float(body.get("speed", 1)))))
            ctl.message = f"Simulation speed x{ctl.speed:g}"
        elif url.path == "/api/preset":
            name = body.get("name")
            if name in PRESETS:
                agents = ctl.settings["agent_count"]
                ctl.preset = name
                ctl.settings = build_settings(name, agent_count=agents)
                ok = ctl.rebuild()
                ctl.message = ""          # no pop-up: the description is in the panel
            else:
                ok = False
        elif url.path == "/api/setting":
            key, value = body.get("key"), body.get("value")
            if key == "fire_origin" and isinstance(value, str):
                ctl.settings["hazard"] = "Fire"
                ok = ctl.change(key, value, f"Fire origin: {FIRE_ORIGINS[value]['label']}")
            elif key == "blocked":
                ok = ctl.change(key, list(value), "Unavailable routes: " +
                                (", ".join(value) if value else "none"))
            elif key in SETTING_RANGES:
                lo, hi, step = SETTING_RANGES[key]
                v = max(lo, min(hi, float(value)))
                if isinstance(lo, int) and isinstance(step, int):
                    v = int(round(v))
                ok = ctl.change(key, v)
                ctl.message = f"{key.replace('_', ' ').capitalize()} set to {v:g}" if ok \
                    else ctl.message
            else:
                ok = False
        elif url.path == "/api/seed":
            ctl.fixed_seed = bool(body.get("fixed", ctl.fixed_seed))
            if "value" in body:
                ctl.seed_value = int(body["value"])
            ok = ctl.rebuild(f"Same seed every run ({ctl.seed_value}): runs repeat exactly"
                             if ctl.fixed_seed else "New random seed every run: results vary")
        elif url.path == "/api/place_fire":
            cell = (int(body["floor"]), int(body["x"]), int(body["y"]))
            room = ctl.sim.environment.room_at(cell) or "corridor"
            old = (ctl.settings["hazard"], ctl.settings["fire_origin"])
            ctl.settings["hazard"] = "Fire"
            ctl.settings["fire_origin"] = cell
            ok = ctl.rebuild(f"Fire placed on floor {cell[0] + 1}, {room}")
            if not ok:
                ctl.settings["hazard"], ctl.settings["fire_origin"] = old
                ctl.rebuild()
                ctl.message = "Fire can't start there (wall or stair). Pick another spot."
        elif url.path == "/api/export":
            summary, timeline, _ = ctl.export()
            ctl.message = (f"Saved to the results folder: {os.path.basename(summary)} "
                           f"and {os.path.basename(timeline)}")
        else:
            return self._json({"ok": False, "message": "unknown request"}, 404)
        with ctl.lock:
            data = controller_payload(ctl)
        data["ok"] = ok
        return self._json(data)


class Server(ThreadingHTTPServer):
    # Reusing the address avoids "port busy" right after a restart on
    # Linux/macOS; on Windows it would let two servers share one port.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def make_server(preferred):
    for port in [preferred] + list(range(preferred + 1, preferred + 20)):
        try:
            return Server((HOST, port), Handler), port
        except OSError:
            continue
    raise SystemExit("No free port found")


def main():
    global CTL, HOST
    CTL = Controller()
    cloud = bool(os.environ.get("PORT"))      # set by hosting services such as Render
    if cloud:
        # Online: listen on all network interfaces, on the port the host gives us.
        HOST = "0.0.0.0"
        server, port = Server((HOST, int(os.environ["PORT"])), Handler), int(os.environ["PORT"])
    else:
        server, port = make_server(PORT)
    url = f"http://{HOST}:{port}"
    print(f"Simulation running at {url}")
    if not cloud:
        print("Your browser should open automatically. Press Ctrl+C here to stop.")
    if "--no-browser" not in sys.argv and not cloud:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.server_close()


if __name__ == "__main__":
    main()