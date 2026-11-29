"""
City surroundings: neighbouring buildings, street traffic, pedestrians
and bystanders who gather to watch the fire.

This is background "life" around the incident. It has its own random
number generator (derived from the simulation seed), so it is reproducible
and it never changes the evacuation results.

Modelling assumptions (for the report):
* Layout (grid units, 1 unit = 0.5 m; the office spans x 0..29, y 0..23):
  a main street south of the site (y 27.5..33.5), a parallel street to
  the north, and two avenues to the west and east, with sidewalks.
* Traffic drives in lanes at 7-11 units/s (13-20 km/h, slow city traffic),
  keeps a safe gap to the car in front and stops behind it.
  When the fire brigade is about to arrive the police close the main
  street in front of the building: cars stop at the closure points and no
  new cars enter that street (they keep driving on the other streets).
* Pedestrians walk along the sidewalks at 2.2-3.0 units/s (1.1-1.5 m/s).
* Bystanders: once the incident is visible (smoke, alarm, sirens), passers-
  by within sight of the building may stop to watch (probability
  CURIOSITY), and more people come out of the nearby buildings over time,
  up to MAX_BYSTANDERS. They gather behind the safety cordon: across the
  street and at the street corners, never inside the cordon. They stay
  while the fire is burning or emergency crews are working and slowly
  leave afterwards.
"""
import math
import random

# ---------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------
X_MIN, X_MAX = -120.0, 170.0
Y_MIN, Y_MAX = -80.0, 95.0

MAIN_STREET = (27.5, 33.5)          # y range
NORTH_STREET = (-26.0, -20.0)       # y range
WEST_AVENUE = (-60.0, -54.0)        # x range
EAST_AVENUE = (100.0, 106.0)        # x range
SIDEWALK = 2.0

# Safety cordon around the site (no bystanders inside).
CORDON = (-36.0, 66.0, -18.0, 26.5)   # x0, x1, y0, y1
# Main street closure points (police), used once the brigade is near.
CLOSURE_WEST_X = -50.0
CLOSURE_EAST_X = 112.0              # east of the avenue the trucks come down

CAR_SPEED = (7.0, 11.0)
CAR_GAP = 7.5                       # bumper-to-bumper target gap (units)
CAR_SPAWN = (2.5, 7.0)              # s between cars per lane
WALK_SPEED = (2.2, 3.0)
PED_SPAWN = (3.0, 7.0)              # s between pedestrians per sidewalk
CURIOSITY = 0.55                    # passer-by stops to watch
MAX_BYSTANDERS = 45
BYSTANDER_ARRIVAL = (3.0, 8.0)      # s between people coming out to watch
NOTICE_DELAY = 20.0                 # s after ignition: smoke visible outside
ALARM_NOTICE = 10.0                 # s after the alarm: bells and evacuees seen

# Earthquake outdoors (PHIVOLCS: move away from buildings, posts and trees,
# drop, cover and hold; drivers pull over and stop until it is over; then
# go to an open area). Values are modelling assumptions.
QUAKE_OUT_FELT_G = 0.05             # ground shaking people outdoors react to
QUAKE_OUT_REACT_MEDIAN = 1.5        # s before they react (lognormal) ...
QUAKE_OUT_REACT_SIGMA = 0.6
QUAKE_OUT_REACT_MAX = 6.0           # ... capped
QUAKE_PANIC_SHARE = 0.25            # x panic sensitivity: run a few metres first
QUAKE_PANIC_RUN = (3.0, 9.0)        # units run before crouching
# Drivers: notice the shaking after a delay, then brake progressively and
# pull over; a few brake hard and stop in their lane.
QUAKE_DRIVER_NOTICE = (0.8, 4.5)    # s
QUAKE_BRAKE = (2.0, 5.0)            # units/s^2 (1-2.5 m/s^2, normal braking)
QUAKE_HARD_BRAKE = 9.0              # units/s^2 (panic stop)
QUAKE_PANIC_DRIVERS = 0.12          # x panic sensitivity
QUAKE_AWAY_FROM_WALL = 4.0          # units: step this far from a facade first
QUAKE_RUN_SPEED = 1.8               # x walking speed for those who run
QUAKE_STAND_UP = (1.5, 5.0)         # s after the shaking before standing up
QUAKE_TO_OPEN_AREA = 0.5            # passers-by who then go to the open park
QUAKE_CAR_RESUME = (5.0, 15.0)      # s after the shaking before driving off
QUAKE_CAR_CAUTION = 0.6             # drive slower afterwards
QUAKE_CAUTION_TIME = 90.0
NEIGHBOUR_EVACUEES = 70             # people evacuating nearby buildings
NEIGHBOUR_RATE = (0.4, 1.6)         # s between them (first ~2 minutes)

CAR_COLOURS = [(60, 90, 160), (170, 40, 40), (220, 220, 225), (40, 40, 46),
               (120, 125, 132), (200, 160, 40), (40, 120, 90), (110, 70, 140),
               (230, 120, 40)]
CLOTHES = [(70, 80, 150), (150, 60, 60), (60, 120, 90), (200, 180, 90),
           (90, 90, 100), (160, 110, 160), (230, 230, 230), (50, 50, 60),
           (180, 120, 70)]


def _lanes():
    """Traffic lanes: (name, start, end). Cars drive start -> end."""
    m0, m1 = MAIN_STREET
    n0, n1 = NORTH_STREET
    w0, w1 = WEST_AVENUE
    e0, e1 = EAST_AVENUE
    return [
        ("main_e", (X_MIN, m1 - 1.5), (X_MAX, m1 - 1.5)),
        ("main_w", (X_MAX, m0 + 1.5), (X_MIN, m0 + 1.5)),
        ("north_e", (X_MIN, n1 - 1.5), (X_MAX, n1 - 1.5)),
        ("north_w", (X_MAX, n0 + 1.5), (X_MIN, n0 + 1.5)),
        ("west_s", (w0 + 1.5, Y_MIN), (w0 + 1.5, Y_MAX)),
        ("west_n", (w1 - 1.5, Y_MAX), (w1 - 1.5, Y_MIN)),
        ("east_s", (e0 + 1.5, Y_MIN), (e0 + 1.5, Y_MAX)),
        ("east_n", (e1 - 1.5, Y_MAX), (e1 - 1.5, Y_MIN)),
    ]


def _sidewalks():
    """Sidewalk centre lines: (start, end); people walk either way."""
    m0, m1 = MAIN_STREET
    n0, n1 = NORTH_STREET
    w0, w1 = WEST_AVENUE
    e0, e1 = EAST_AVENUE
    h = SIDEWALK / 2.0
    return [
        ((X_MIN, m0 - h), (X_MAX, m0 - h)),      # north side of main street
        ((X_MIN, m1 + h), (X_MAX, m1 + h)),      # south side of main street
        ((X_MIN, n0 - h), (X_MAX, n0 - h)),
        ((X_MIN, n1 + h), (X_MAX, n1 + h)),
        ((w0 - h, Y_MIN), (w0 - h, Y_MAX)),
        ((w1 + h, Y_MIN), (w1 + h, Y_MAX)),
        ((e0 - h, Y_MIN), (e0 - h, Y_MAX)),
        ((e1 + h, Y_MIN), (e1 + h, Y_MAX)),
    ]


def city_buildings():
    """
    Neighbouring buildings (fixed layout, the same in every run):
    list of (x0, x1, y0, y1, height, colour). Heights in view units
    (about 4 units per storey).
    """
    rng = random.Random(2024)
    palette = [(150, 140, 128), (128, 132, 142), (170, 160, 140), (112, 118, 128),
               (160, 150, 150), (140, 150, 160), (120, 110, 100), (176, 172, 160)]
    out = []

    def row(x0, x1, y0, y1, hmin, hmax, wmin=10, wmax=20, gap=2.0):
        x = x0
        while x < x1 - 6:
            w = min(rng.uniform(wmin, wmax), x1 - x)
            h = rng.choice(range(int(hmin), int(hmax) + 1, 4))
            out.append((x, x + w, y0, y1, float(h), rng.choice(palette)))
            x += w + gap

    m0, m1 = MAIN_STREET
    n0, n1 = NORTH_STREET
    w0, w1 = WEST_AVENUE
    e0, e1 = EAST_AVENUE
    s = SIDEWALK
    # South of the main street: low shops / houses (do not hide the view).
    row(w1 + s + 1, -6, m1 + s + 1.5, m1 + s + 15, 8, 16)
    row(70, e0 - s - 1, m1 + s + 1.5, m1 + s + 15, 8, 16)
    # Small park opposite the office (gap in the south row, x -6..70).
    # Further south: taller blocks.
    row(w1 + s + 1, e0 - s - 1, m1 + s + 24, m1 + s + 40, 16, 32)
    # North of the north street: office towers.
    row(w1 + s + 1, e0 - s - 1, Y_MIN + 6, n0 - s - 2, 24, 48, 14, 24)
    # Between the north street and the site: the neighbours.
    out.append((w1 + s + 1, -40.0, n1 + s + 1, 8.0, 20.0, (150, 140, 128)))
    out.append((70.0, e0 - s - 1, n1 + s + 1, 20.0, 24.0, (128, 132, 142)))
    # West of the west avenue and east of the east avenue.
    for ya, yb in ((Y_MIN + 6, n0 - s - 2), (n1 + s + 1, m0 - s - 1),
                   (m1 + s + 1, Y_MAX - 6)):
        row(X_MIN + 4, w0 - s - 1, ya, yb, 12, 36, 12, 22)
        row(e1 + s + 1, X_MAX - 4, ya, yb, 12, 36, 12, 22)
    return out


def park_area():
    m1 = MAIN_STREET[1]
    return (-4.0, 68.0, m1 + SIDEWALK + 1.5, m1 + SIDEWALK + 18.0)


def street_trees():
    """Trees along the sidewalks and in the park (fixed)."""
    trees = []
    m0, m1 = MAIN_STREET
    for x in range(-110, 165, 14):
        if not (CORDON[0] - 2 < x < CORDON[1] + 2):
            trees.append((float(x), m0 - SIDEWALK - 0.8))
        trees.append((float(x) + 7, m1 + SIDEWALK + 0.8))
    px0, px1, py0, py1 = park_area()
    rng = random.Random(7)
    for _ in range(16):
        trees.append((rng.uniform(px0 + 3, px1 - 3), rng.uniform(py0 + 4, py1 - 2)))
    return trees


def parked_cars():
    """Cars parked along the north street and the avenues (fixed)."""
    rng = random.Random(11)
    cars = []
    n0, n1 = NORTH_STREET
    for x in range(-100, 160, 9):
        if rng.random() < 0.55:
            cars.append(((float(x), n1 - 0.2), (1.0, 0.0), rng.choice(CAR_COLOURS)))
    for avenue in (WEST_AVENUE, EAST_AVENUE):
        for y in range(-70, 90, 9):
            if MAIN_STREET[0] - 4 < y < MAIN_STREET[1] + 4 or \
                    NORTH_STREET[0] - 4 < y < NORTH_STREET[1] + 4:
                continue
            if rng.random() < 0.5:
                cars.append(((avenue[1] - 0.2, float(y)), (0.0, 1.0), rng.choice(CAR_COLOURS)))
    return cars


# ---------------------------------------------------------------------
# Moving things
# ---------------------------------------------------------------------
class Car:
    def __init__(self, lane, speed, colour):
        self.lane = lane                 # (name, start, end)
        self.s = 0.0                     # distance along the lane
        self.speed = speed
        self.v = speed
        self.colour = colour
        _, a, b = lane
        self.length = math.hypot(b[0] - a[0], b[1] - a[1])
        self.heading = ((b[0] - a[0]) / self.length, (b[1] - a[1]) / self.length)
        self.done = False
        self.offset = 0.0                # pulled over towards the kerb
        self.yielding = False

    @property
    def pos(self):
        _, a, _ = self.lane
        hx, hy = self.heading
        return (a[0] + hx * self.s - hy * self.offset,
                a[1] + hy * self.s + hx * self.offset)


class Pedestrian:
    def __init__(self, pid, pos, route, speed, colour, rng):
        self.id = pid
        self.pos = list(pos)
        self.route = list(route)
        self.speed = speed
        self.colour = colour
        self.state = "walking"          # walking / to watch / watching / leaving
        self.watch_spot = None
        self.phone = rng.random() < 0.45
        self.fidget = rng.uniform(0, 6.28)
        self.done = False
        # Earthquake
        self.quake = None               # None / react / away / cover / run / freeze / stand
        self.quake_timer = 0.0
        self.saved = None               # (state, route) to resume afterwards
        self.dch = True

    @property
    def moving(self):
        if self.quake == "react":
            return bool(self.saved and self.saved[0] in ("walking", "leaving", "to watch")
                        and self.route)
        if self.quake in ("cover", "stand", "freeze"):
            return False
        if self.quake in ("away", "run", "panic"):
            return True
        return self.state in ("walking", "to watch", "leaving", "to open area")

    def step(self, dt):
        step = self.speed * dt
        while self.route and step > 1e-9:
            tx, ty = self.route[0]
            d = math.hypot(tx - self.pos[0], ty - self.pos[1])
            if d <= step:
                self.pos = [tx, ty]
                step -= d
                self.route.pop(0)
            else:
                self.pos[0] += (tx - self.pos[0]) / d * step
                self.pos[1] += (ty - self.pos[1]) / d * step
                step = 0.0
        return not self.route


class CityLife:
    def __init__(self, sim, seed):
        self.sim = sim
        self.rng = random.Random((int(seed) * 7919 + 17) & 0xFFFFFFFF)
        self.buildings = city_buildings()
        self.trees = street_trees()
        self.parked = parked_cars()
        self.park = park_area()
        self.cars = []
        self.pedestrians = []
        self.lanes = _lanes()
        self.sidewalks = _sidewalks()
        self._lane_timer = {lane[0]: self.rng.uniform(0, 4) for lane in self.lanes}
        self._walk_timer = [self.rng.uniform(0, 3) for _ in self.sidewalks]
        self._crowd_timer = 0.0
        self._next_id = 0
        self._spots = self._watch_spots()
        self._used_spots = set()
        self.road_closed = False
        self.peak_bystanders = 0
        self.time = 0.0
        # Earthquake
        self.quake_was_shaking = False
        self.quake_end_time = None
        self.neighbour_count = 0
        self._neighbour_timer = 0.0
        self._open_spots = self._open_area_spots()
        self._used_open = set()
        self.dch_share = float(sim.settings.get("eq_dch", 1.0))
        self.panic = float(sim.settings.get("panic_sensitivity", 1.0))
        # Start with the streets already busy.
        for _ in range(int(40 / 0.25)):
            self._step(0.25, warmup=True)

    # -----------------------------------------------------------------
    def _watch_spots(self):
        """Places behind the cordon from where the building can be seen."""
        spots = []
        m1 = MAIN_STREET[1]
        jitter = random.Random(99)
        # Across the main street, opposite the building: a crowd several
        # people deep on the sidewalk and the edge of the park.
        for row in range(5):
            y = m1 + 0.8 + row * 1.25
            for i in range(44):
                x = -22.0 + i * 1.65 + (0.8 if row % 2 else 0.0)
                spots.append((x + jitter.uniform(-0.35, 0.35), y + jitter.uniform(-0.3, 0.3)))
        # Groups at the corners of the cordon (west and east).
        for k in range(12):
            dx, dy = (k % 4) * 1.3, (k // 4) * 1.4
            spots.append((CORDON[0] - 2.5 - dx, 9.0 + dy))
            spots.append((CORDON[1] + 2.5 + dx, 9.0 + dy))
        return spots

    def _open_area_spots(self):
        """Places to gather in the park, away from trees and buildings."""
        px0, px1, py0, py1 = park_area()
        spots = []
        for i in range(int((px1 - px0 - 6) / 2.2)):
            for j in range(int((py1 - py0 - 4) / 2.2)):
                x, y = px0 + 3 + i * 2.2 + (1.1 if j % 2 else 0), py0 + 2 + j * 2.2
                if all(math.hypot(x - tx, y - ty) > 2.8 for tx, ty in self.trees):
                    spots.append((x, y))
        return spots

    def _quake_level(self):
        hz = self.sim.hazard
        if not hasattr(hz, "ground_level"):
            return 0.0, None
        return hz.ground_level()

    def _near_facade(self, pos):
        """Closest building edge within QUAKE_AWAY_FROM_WALL: step-away target."""
        x, y = pos
        best = None
        rects = [(b[0], b[1], b[2], b[3]) for b in self.buildings] + [(-1.0, 30.0, -1.0, 24.0)]
        for x0, x1, y0, y1 in rects:
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            d = math.hypot(dx, dy)
            if d < QUAKE_AWAY_FROM_WALL and (best is None or d < best[0]):
                # Away from the nearest side.
                cx, cy = min(max(x, x0), x1), min(max(y, y0), y1)
                vx, vy = x - cx, y - cy
                n = math.hypot(vx, vy) or 1.0
                best = (d, (x + vx / n * (QUAKE_AWAY_FROM_WALL - d + 0.5),
                            y + vy / n * (QUAKE_AWAY_FROM_WALL - d + 0.5)))
        if best and self.inside_cordon(best[1]):
            return None                       # never step inside the police cordon
        return best[1] if best else None

    def _quake_people(self, dt, level, shaking):
        """Pedestrians and bystanders during and after the earthquake."""
        rng = self.rng
        for p in self.pedestrians:
            if shaking:
                if p.quake in (None, "stand"):
                    if p.quake is None:
                        p.saved = (p.state, list(p.route))
                        p.dch = rng.random() < self.dch_share
                    p.quake = "react"
                    p.quake_timer = min(QUAKE_OUT_REACT_MAX, rng.lognormvariate(
                        math.log(QUAKE_OUT_REACT_MEDIAN), QUAKE_OUT_REACT_SIGMA))
                    p.panicked = rng.random() < min(0.6, QUAKE_PANIC_SHARE * self.panic)
                elif p.quake == "react":
                    p.quake_timer -= dt
                    # Until they react, people who were walking keep walking.
                    if p.saved and p.saved[0] in ("walking", "leaving", "to watch") and p.route:
                        p.step(dt)
                    if p.quake_timer <= 0:
                        if p.dch and getattr(p, "panicked", False):
                            # Panics: runs a few metres (away from walls) first.
                            away = self._near_facade(p.pos)
                            if away is None:
                                ang = rng.uniform(0, 6.283)
                                d = rng.uniform(*QUAKE_PANIC_RUN)
                                away = (p.pos[0] + d * math.cos(ang), p.pos[1] + d * math.sin(ang))
                            if not self.inside_cordon(away):
                                p.quake, p.route = "panic", [away]
                                continue
                        if not p.dch:
                            # Runs - away from the nearest wall, or on ahead.
                            p.quake = "run"
                            away = self._near_facade(p.pos)
                            if away is None:
                                ang = rng.uniform(0, 6.283)
                                away = (p.pos[0] + 6 * math.cos(ang), p.pos[1] + 6 * math.sin(ang))
                            p.route = [] if self.inside_cordon(away) else [away]
                        else:
                            away = self._near_facade(p.pos)
                            if away:
                                p.quake, p.route = "away", [away]
                            else:
                                p.quake = "cover"
                elif p.quake == "away":
                    if p.step(dt * 1.3):
                        p.quake = "cover"
                elif p.quake == "panic":
                    if not p.route or p.step(dt * QUAKE_RUN_SPEED):
                        p.quake = "cover"
                elif p.quake == "run":
                    if not p.route or p.step(dt * QUAKE_RUN_SPEED):
                        p.quake = "freeze"           # stands bracing until it stops
            else:
                if p.quake in ("react", "away", "cover", "run", "freeze", "panic"):
                    p.quake = "stand"
                    p.quake_timer = rng.uniform(*QUAKE_STAND_UP)
                elif p.quake == "stand":
                    p.quake_timer -= dt
                    if p.quake_timer <= 0:
                        p.quake = None
                        self._after_quake(p)

    def _open_spot(self):
        free = [i for i in range(len(self._open_spots)) if i not in self._used_open]
        if not free:
            return None
        i = free[int(self.rng.random() * len(free))]
        self._used_open.add(i)
        return self._open_spots[i]

    def _after_quake(self, p):
        """Shaking over: carry on, or move to the open area and wait there."""
        state, route = p.saved or ("walking", [])
        p.saved = None
        if state in ("walking", "leaving") and self.rng.random() < QUAKE_TO_OPEN_AREA:
            spot = self._open_spot()
            if spot:
                p.state, p.route = "to open area", [spot]
                return
        if state in ("to watch", "watching") and p.watch_spot is not None:
            p.state = "to watch"
            p.route = self._route_to_spot(p, self._spots[p.watch_spot])
            return
        if state == "gathered":
            p.state = "gathered"
            return
        p.state = state
        p.route = route if route else [p.pos]

    def _neighbours_evacuate(self, dt):
        """Workers from the surrounding buildings evacuate into the park."""
        if self.neighbour_count >= NEIGHBOUR_EVACUEES or self.quake_end_time is None:
            return
        if self.sim.elapsed - self.quake_end_time > 150.0:
            return
        self._neighbour_timer -= dt
        if self._neighbour_timer > 0:
            return
        self._neighbour_timer = self.rng.uniform(*NEIGHBOUR_RATE)
        near = [b for b in self.buildings if -50 < b[0] < 90 and -10 < b[2] < 80
                and b[2] > MAIN_STREET[1]] or self.buildings
        bx0, bx1, by0, by1, _, _ = self.rng.choice(near)
        door = (self.rng.uniform(bx0 + 1, bx1 - 1), by0 - 0.8)
        spot = self._open_spot()
        if spot is None:
            return
        p = self._new_pedestrian(door, spot)
        p.state = "to open area"
        p.neighbour = True
        self.pedestrians.append(p)
        self.neighbour_count += 1

    def incident_visible(self):
        sim = self.sim
        alarm = sim.settings.get("alarm_delay", 0.0) + ALARM_NOTICE
        if sim.scenario != "Fire":
            return sim.elapsed > alarm
        return sim.elapsed > min(NOTICE_DELAY, alarm)

    def incident_active(self):
        sim = self.sim
        hazard = sim.hazard
        if getattr(hazard, "fire", None):
            return True
        brigade = getattr(sim, "brigade", None)
        if brigade is not None and brigade.firefighters and \
                not all(ff.done for ff in brigade.firefighters):
            return True
        ems = getattr(sim, "ems", None)
        if ems is not None and ems.waiting:
            return True
        return sim.elapsed < 60.0

    @property
    def bystanders(self):
        return [p for p in self.pedestrians if p.state in ("to watch", "watching")]

    # -----------------------------------------------------------------
    def update(self, dt):
        self._step(dt)

    def _step(self, dt, warmup=False):
        self.time += dt
        sim = self.sim
        brigade = getattr(sim, "brigade", None)
        if not warmup and brigade is not None and \
                sim.elapsed >= brigade.arrival_time - 25.0:
            self.road_closed = True
        level, _ = self._quake_level()
        shaking = (not warmup) and level >= QUAKE_OUT_FELT_G
        if self.quake_was_shaking and not shaking:
            self.quake_end_time = sim.elapsed
        self.quake_was_shaking = shaking
        self.shaking = shaking
        self._update_cars(dt)
        self._update_pedestrians(dt, warmup)
        if not warmup and hasattr(sim.hazard, "ground_level"):
            self._quake_people(dt, level, shaking)
            self._neighbours_evacuate(dt)

    # ---- traffic ------------------------------------------------------
    def _update_cars(self, dt):
        rng = self.rng
        for lane in self.lanes:
            name = lane[0]
            self._lane_timer[name] -= dt
            closed = self.road_closed and name.startswith("main")
            if getattr(self, "shaking", False):
                closed = True                     # nobody drives into the shaking
            if self._lane_timer[name] <= 0 and not closed:
                self._lane_timer[name] = rng.uniform(*CAR_SPAWN)
                first = [c for c in self.cars if c.lane[0] == name and c.s < CAR_GAP + 6]
                if not first:
                    self.cars.append(Car(lane, rng.uniform(*CAR_SPEED),
                                         rng.choice(CAR_COLOURS)))
        # Emergency vehicles with sirens: cars near them pull over and stop.
        sirens = []
        sim = self.sim
        for v in list(getattr(getattr(sim, "brigade", None), "trucks", [])) + \
                [a.vehicle for a in getattr(getattr(sim, "ems", None), "ambulances", [])]:
            if v.visible and not v.arrived:
                sirens.append(v.pos)
        quake_stop = getattr(self, "shaking", False)
        after = self.quake_end_time
        rng = self.rng
        for c in self.cars:
            x, y = c.pos
            c.yielding = any(math.hypot(x - sx, y - sy) < 28.0 for sx, sy in sirens)
            # Earthquake: each driver notices after a moment, then brakes
            # progressively and pulls over (a few panic and stop in lane);
            # they drive off a little after the shaking ends.
            c.quake_brake = 0.0
            if quake_stop:
                if getattr(c, "quake_notice", None) is None:
                    c.quake_notice = rng.uniform(*QUAKE_DRIVER_NOTICE)
                    c.quake_panic = rng.random() < min(0.5, QUAKE_PANIC_DRIVERS * self.panic)
                    c.quake_decel = QUAKE_HARD_BRAKE if c.quake_panic else rng.uniform(*QUAKE_BRAKE)
                    c.quake_wait = rng.uniform(*QUAKE_CAR_RESUME)
                c.quake_notice -= dt
                if c.quake_notice <= 0:
                    c.quake_brake = c.quake_decel
            elif getattr(c, "quake_notice", None) is not None:
                if after is not None and sim.elapsed - after < c.quake_wait:
                    c.quake_brake = c.quake_decel        # still stopped, waiting
                else:
                    c.quake_notice = None
            pull = c.quake_brake > 0 and not getattr(c, "quake_panic", False)
            goal = 1.8 if (c.yielding or pull) else 0.0
            c.offset += (goal - c.offset) * min(1.0, dt * (1.2 if pull else 2.5))
        by_lane = {}
        for c in self.cars:
            by_lane.setdefault(c.lane[0], []).append(c)
        for name, cars in by_lane.items():
            cars.sort(key=lambda c: -c.s)
            ahead = None
            for c in cars:
                limit = c.length
                if self.road_closed and name.startswith("main"):
                    stop_x = CLOSURE_WEST_X if name == "main_e" else CLOSURE_EAST_X
                    x = c.pos[0]
                    before = (x < stop_x - 0.5) if name == "main_e" else (x > stop_x + 0.5)
                    if before:
                        limit = min(limit, abs(stop_x - c.lane[1][0]) - 3.0)
                if ahead is not None:
                    limit = min(limit, ahead.s - CAR_GAP)
                target = c.speed if limit - c.s > 10 else c.speed * max(0.0, (limit - c.s) / 10)
                if self.quake_end_time is not None and \
                        self.sim.elapsed - self.quake_end_time < QUAKE_CAUTION_TIME:
                    target *= QUAKE_CAR_CAUTION
                if c.yielding:
                    target = 0.0
                if c.quake_brake > 0:
                    c.v = max(0.0, c.v - c.quake_brake * dt)     # progressive braking
                    target = min(target, c.v)
                c.v += (target - c.v) * min(1.0, dt * 2.0)
                c.s = min(max(c.s, limit), c.s + c.v * dt) if limit >= c.s else c.s
                if c.s >= c.length - 0.5:
                    c.done = True
                ahead = c
        self.cars = [c for c in self.cars if not c.done]

    # ---- pedestrians and bystanders -----------------------------------
    def _new_pedestrian(self, start, end, speed=None):
        rng = self.rng
        self._next_id += 1
        return Pedestrian(self._next_id, start, [end], speed or rng.uniform(*WALK_SPEED),
                          rng.choice(CLOTHES), rng)

    def _free_spot(self, pos):
        free = [i for i in range(len(self._spots)) if i not in self._used_spots]
        if not free:
            return None
        # Best view first (opposite the building, close to the tape), then
        # closeness; a little randomness so the crowd mixes.
        view_x = 15.0

        def score(i):
            sx, sy = self._spots[i]
            return (abs(sx - view_x) * 0.8 + (sy - MAIN_STREET[1]) * 2.0
                    + 0.15 * math.hypot(sx - pos[0], sy - pos[1]))
        free.sort(key=score)
        i = free[min(len(free) - 1, int(self.rng.random() * 3))]
        self._used_spots.add(i)
        return i

    def _route_to_spot(self, p, spot):
        """Walk along the sidewalk, cross at the cordon edge if needed."""
        sx, sy = spot
        x, y = p.pos
        m0, m1 = MAIN_STREET
        north_side = y < m0
        spot_south = sy > m1
        route = []
        if north_side and spot_south:
            # Cross the main street outside the cordon (police tape).
            cross_x = CORDON[0] - 2.0 if x < (CORDON[0] + CORDON[1]) / 2 else CORDON[1] + 2.0
            route += [(cross_x, y), (cross_x, m1 + 1.0)]
        elif not north_side and not spot_south and sy < m0:
            cross_x = CORDON[0] - 2.0 if sx < (CORDON[0] + CORDON[1]) / 2 else CORDON[1] + 2.0
            route += [(cross_x, y), (cross_x, m0 - 1.0)]
        route.append((sx, sy))
        return route

    def _update_pedestrians(self, dt, warmup):
        rng = self.rng
        visible = (not warmup) and self.incident_visible()
        active = (not warmup) and self.incident_active()

        # Passers-by on the sidewalks.
        for i, (a, b) in enumerate(self.sidewalks):
            self._walk_timer[i] -= dt
            if self._walk_timer[i] <= 0:
                self._walk_timer[i] = rng.uniform(*PED_SPAWN)
                if getattr(self, "shaking", False):
                    continue          # nobody sets off while the ground shakes
                if i == 0 and visible:
                    continue          # sidewalk in front of the fire is closed
                start, end = (a, b) if rng.random() < 0.5 else (b, a)
                p = self._new_pedestrian(start, end)
                self.pedestrians.append(p)

        # People coming out of the nearby buildings to watch.
        if visible and active and len(self.bystanders) < MAX_BYSTANDERS:
            self._crowd_timer -= dt
            if self._crowd_timer <= 0:
                self._crowd_timer = rng.uniform(*BYSTANDER_ARRIVAL)
                bx0, bx1, by0, by1, _, _ = rng.choice(
                    [b for b in self.buildings if abs(b[0]) < 110 and b[2] < 80])
                door = (rng.uniform(bx0, bx1), by0 - 0.8 if by0 > MAIN_STREET[1]
                        else by1 + 0.8)
                p = self._new_pedestrian(door, door)
                self._make_bystander(p)
                self.pedestrians.append(p)

        for p in self.pedestrians:
            if p.quake is not None:
                continue                        # earthquake response (see _quake_people)
            if p.state == "to open area":
                if p.step(dt):
                    p.state = "gathered"
                continue
            if p.state == "gathered":
                p.fidget += dt
                continue
            if p.state == "walking":
                if visible and active and len(self.bystanders) < MAX_BYSTANDERS \
                        and not getattr(p, "decided", False):
                    near = (CORDON[0] - 30 < p.pos[0] < CORDON[1] + 30
                            and CORDON[2] - 25 < p.pos[1] < MAIN_STREET[1] + 8)
                    if near:
                        p.decided = True
                        if rng.random() < CURIOSITY:
                            self._make_bystander(p)
                if p.state == "walking" and p.step(dt):
                    p.done = True
            elif p.state == "to watch":
                if p.step(dt):
                    p.state = "watching"
            elif p.state == "watching":
                p.fidget += dt
                if not active and rng.random() < dt / 25.0:
                    self._leave(p)
            elif p.state == "leaving":
                if p.step(dt):
                    p.done = True
        for p in self.pedestrians:
            if p.done and p.watch_spot is not None:
                self._used_spots.discard(p.watch_spot)
                p.watch_spot = None
        self.pedestrians = [p for p in self.pedestrians if not p.done]
        if not warmup:
            self.peak_bystanders = max(self.peak_bystanders, len(self.bystanders))

    def _make_bystander(self, p):
        i = self._free_spot(p.pos)
        if i is None:
            return
        p.watch_spot = i
        p.state = "to watch"
        p.route = self._route_to_spot(p, self._spots[i])

    def _leave(self, p):
        if p.watch_spot is not None:
            self._used_spots.discard(p.watch_spot)
            p.watch_spot = None
        p.state = "leaving"
        m1 = MAIN_STREET[1]
        y = m1 + SIDEWALK / 2.0 if p.pos[1] > MAIN_STREET[0] else MAIN_STREET[0] - SIDEWALK / 2.0
        end_x = X_MIN if p.pos[0] < 20 else X_MAX
        p.route = [(p.pos[0], y), (end_x, y)]

    # -----------------------------------------------------------------
    def inside_cordon(self, pos):
        x0, x1, y0, y1 = CORDON
        return x0 < pos[0] < x1 and y0 < pos[1] < y1