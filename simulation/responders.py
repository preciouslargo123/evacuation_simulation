"""
Fire brigade response: dispatch, size-up, tactics, rescue, suppression,
search and recovery.

The sequence follows standard fireground practice (simplified):

  1. Alarm -> dispatch. Travel time varies from run to run (lognormal
     factor around the median response time); a second truck follows
     a few seconds to tens of seconds later.
  2. SIZE-UP on arrival: how big is the fire, and is anyone known to be
     trapped? Three tactical modes:
       OFFENSIVE  small fire: crews go inside, attack the fire and search.
       DEFENSIVE  large fire, nobody known trapped: nobody enters; hoses
                  are used from outside (through windows, aerial ladder for
                  upper floors) until the fire is knocked down.
       RESCUE     large fire, people trapped or unaccounted for (the fire
                  warden's headcount at the assembly points is short): the
                  search & rescue crew RUNS in to get them while the hose
                  crew attacks from outside.
     When the fire is knocked down (few cells burning) or the exterior
     attack has run for DEFENSIVE_MAX seconds, the mode becomes OFFENSIVE.
  3. Interior attack and PRIMARY SEARCH: every room, corridor section and
     stair landing is checked, fire floor and floor above first. Entering a
     room clears it: anyone in that room is found.
  4. SECONDARY SEARCH: once the fire is out and the primary search is done,
     any casualty not yet recovered is located and brought out.
  5. Crew returns to the trucks: operation complete.

CREW ROLES (the work is divided, as on a real fireground):
  * COMMAND  incident commander - stays outside at the command post and
             directs the operation (first truck; from 5 firefighters).
  * PUMP     pump operator - stays at the first truck and supplies water
             to the hose lines (from 6 firefighters).
  * HOSE     attack crew - takes hose lines to the fire (inside, or from
             outside in defensive mode). Only rescues someone when no search
             crew is available.
  * SEARCH   search & rescue crew (second truck) - searches rooms, rescues
             and brings out people, recovers casualties. Does not fight the
             fire while there is still someone to find.
  With few firefighters the roles that matter most are filled first
  (hose, then search).

Modelling assumptions (for the report):
* Firefighters wear breathing apparatus and protective gear: no smoke or
  heat dose, not slowed by smoke.
* People can only be rescued once located: trapped occupants and those
  at a stair-landing refuge can call for help; anyone who collapsed must
  be found by searching.
* Exterior streams reach burning cells within EXTERIOR_REACH cells of the
  firefighter's position on any floor (an elevated stream is assumed for
  upper floors) and are less effective than an interior attack.
* Outside the building, people and vehicles move along straight waypoints
  around the building footprint (the street is not part of the grid).
"""
import math

from algorithms.pathfinding import astar
from simulation.agents import MobileAgent, normalize_cell
from hazards.earthquake import (FORCE_DOOR_TIME, CLEAR_DEBRIS_TIME, EXTRICATE_TIME,
                                QUAKE_RESPONSE_FACTOR)

# Movement
FIREFIGHTER_SPEED = 2.6          # cells/s (1.3 m/s, walking in full gear)
OUTSIDE_WALK_SPEED = 3.0         # cells/s on open ground outside
RUN_SPEED = 3.2                  # rescue team running in (1.6 m/s)
CARRY_SPEED_FACTOR = 0.55        # carrying a person
FF_STAIR_CLIMB_FACTOR = 0.55     # climbing stairs in full gear with equipment (assumed)
TRUCK_SPEED = 14.0               # cells/s through the city (25 km/h, visual)

# Suppression
SUPPRESSION_RANGE = 7            # interior hose stream: cells (3.5 m), same
                                 # floor, needs a clear line of sight
SUPPRESSION_RATE = 0.9           # interior: extinguish rate per cell per s
SUPPRESSION_MAX_CELLS = 8        # cells one interior stream works at once
EXTERIOR_REACH = 8               # exterior stream reach (cells, plan view)
EXTERIOR_RATE = 0.35             # exterior: extinguish rate per cell per s
# Water supply and how much fire one stream can control (assumptions):
# * no water until the pump operator has the pump running and the lines
#   charged (PUMP_PRIME_TIME after reaching the pump), or - with no pump
#   operator - TANK_WATER_DELAY after the first truck arrives;
# * a 470 L/min hand line absorbs about 6 MW (a third of the water fully
#   turning to steam), an exterior stream about 15 MW. Against a bigger
#   room fire the extinguishing rate falls in proportion, so a fully
#   developed room takes much longer to control than a small fire.
PUMP_PRIME_TIME = 15.0
TANK_WATER_DELAY = 40.0
HOSE_CAPACITY_KW = 6000.0
EXTERIOR_CAPACITY_KW = 15000.0
EXTERIOR_MAX_CELLS = 6           # cells one exterior stream works at once
FIRE_PATH_COST = 6.0             # route cost of a burning cell

# Tactics
BIG_FIRE = 60                    # burning cells: too large to enter
SAFE_ENTRY = 25                  # burning cells: knocked down, enter
DEFENSIVE_MAX = 120.0            # s of exterior attack before entering anyway
SIZE_UP_INTERVAL = 2.0

# Search
SEE_RANGE = 4                    # cells: people this close are found
ROOM_SIGHT = 9                   # cells: people in the same room are found
SEARCH_RADIUS = 2.5              # cells: a search point counts as checked
TASK_INTERVAL = 1.0

# Fleet and site layout (grid units; the building spans x 0..29, y 0..23)
FIREFIGHTERS_PER_TRUCK = 4
SECOND_TRUCK_DELAY = (4.0, 30.0)
ROAD_Y = 30.0
ROAD_START_X = 103.0             # emergency vehicles come down the east avenue
AVENUE_START_Y = -80.0           # ... from the north edge of the map
TRUCK_SPOTS = [(-7.0, 15.0), (36.0, 15.0), (14.5, 28.0)]
AMBULANCE_SPOT = (-14.0, 19.0)
# Holding area for the deceased: behind the building (north-west), screened,
# and well away from the assembly point, triage and ambulances, out of
# sight of evacuees and bystanders. Bodies are laid side by side, not piled.
HOLDING_SETUP_TIME = 40.0                        # s to put up the screens (assumed)
HOLDING_RECT = (-28.0, -14.0, -17.0, -3.0)       # x0, x1, y0, y1
CASUALTY_AREA = (-21.0, -10.0)                   # centre (for the sign)
HOLDING_COLS = 6
HOLDING_COL_GAP = 1.9                            # across the bodies
HOLDING_ROW_GAP = 4.3                            # along the bodies (a body is ~3.3 long)


def holding_spot(n):
    """Place for the n-th recovered body: rows of HOLDING_COLS, side by side."""
    x0, x1, y0, y1 = HOLDING_RECT
    rows = max(1, int((y1 - y0 - 1.0) // HOLDING_ROW_GAP))
    col, row = n % HOLDING_COLS, (n // HOLDING_COLS) % rows
    layer = n // (HOLDING_COLS * rows)            # more bodies than spaces: offset
    return [x0 + 1.6 + col * HOLDING_COL_GAP + 0.9 * layer,
            y0 + 2.5 + row * HOLDING_ROW_GAP]


def _route_point(route, distance):
    """Position after travelling `distance` along a polyline."""
    for (x0, y0), (x1, y1) in zip(route, route[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        if distance <= seg:
            t = distance / seg if seg > 0 else 1.0
            return (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t), (x1 - x0, y1 - y0)
        distance -= seg
    if len(route) < 2:
        return route[-1], (0, 0)
    (xa, ya), (xb, yb) = route[-2], route[-1]
    return route[-1], (xb - xa, yb - ya)


def _route_length(route):
    return sum(math.hypot(x1 - x0, y1 - y0)
               for (x0, y0), (x1, y1) in zip(route, route[1:]))


def outside_route(env, a, b):
    """Waypoints from a to b (grid units, outside) that go around the
    building footprint instead of through it."""
    x0, y0, x1, y1 = -2.5, -2.5, env.width + 1.5, env.height + 1.5
    bx0, by0, bx1, by1 = -0.6, -0.6, env.width - 0.4, env.height - 0.4

    def crosses(p, q):
        for i in range(1, 20):
            t = i / 20.0
            x = p[0] + (q[0] - p[0]) * t
            y = p[1] + (q[1] - p[1]) * t
            if bx0 < x < bx1 and by0 < y < by1:
                return True
        return False

    a, b = tuple(a), tuple(b)
    if not crosses(a, b):
        return [a, b]
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def ring_side(p):
        """Side of the ring a point belongs to: 0 north, 1 east, 2 south,
        3 west. Points outside the ring use the side they are beyond."""
        beyond = [y0 - p[1], p[0] - x1, p[1] - y1, x0 - p[0]]
        if max(beyond) > 0:
            return beyond.index(max(beyond))
        d = [abs(p[1] - y0), abs(p[0] - x1), abs(p[1] - y1), abs(p[0] - x0)]
        return d.index(min(d))

    sa, sb = ring_side(a), ring_side(b)
    best = None
    for step in (1, -1):
        route, side = [a], sa
        while side != sb:
            corner = corners[(side + 1) % 4] if step == 1 else corners[side]
            route.append(corner)
            side = (side + step) % 4
        route.append(b)
        if best is None or _route_length(route) < _route_length(best):
            best = route
    return best


class Vehicle:
    """A fire truck or ambulance driving along a fixed route (visual)."""

    def __init__(self, kind, route, arrival_time):
        self.kind = kind
        self.route = route
        self.arrival_time = arrival_time
        self.length = _route_length(route)
        self.start_time = arrival_time - self.length / TRUCK_SPEED
        self.pos = route[0]
        self.heading = (route[1][0] - route[0][0], route[1][1] - route[0][1])
        self.visible = False
        self.arrived = False

    def update(self, t):
        self.visible = t >= self.start_time
        if not self.visible:
            return
        travelled = min(self.length, (t - self.start_time) * TRUCK_SPEED)
        self.pos, heading = _route_point(self.route, travelled)
        if heading != (0, 0):
            self.heading = heading
        self.arrived = travelled >= self.length - 1e-6


class Firefighter(MobileAgent):
    uses_capacity = False      # firefighters squeeze past occupants

    ROLE_LABELS = {"attack": "HOSE", "search": "SEARCH", "command": "COMMAND",
                   "pump": "PUMP"}

    def __init__(self, ff_id, truck, role, start_pos):
        self.id = ff_id
        self.truck = truck
        self.role = role                 # "attack", "search", "command", "pump"
        self.rescue_team = role == "search"   # may run in during RESCUE mode
        self.support = role in ("command", "pump")   # never enter the building
        self.inside = False
        self.done = False
        self.outside_pos = start_pos
        self.outside_route = [start_pos, start_pos]
        self.outside_progress = 0.0
        self.outside_purpose = None      # "enter", "exterior", "return"
        self.exterior_spot = None
        self.reposition_timer = 0.0
        self.entry_exit = None
        self.cell = (0, 0, 0)
        self.position = [0.0, 0.0, 0.0]
        self.path = []
        self.congestion_timer = 0.0
        self.distance_travelled = 0.0

        self.state = "Deploying"
        self.task = None     # ("rescue", occ) ("fire", cell) ("search", cell)
                             # ("recover", body) ("leave", None)
        self.carrying = None
        self.escorting = None
        self.task_timer = 0.0
        self.replan_timer = 0.0
        self.spraying = None             # cell being sprayed (for drawing)
        self._hose_job = False           # a search crew reassigned to the fire
        self._blocked = False            # fire on the path ahead
        self.running = False
        self.rescues = 0
        self.recoveries = 0
        self.forced = 0                 # jammed doors forced / debris cleared
        self.work_timer = 0.0
        self.covering = False
        self.extinguished = 0
        # Firefighting lift (Phase II)
        self.in_lift = None
        self.lift_stop = None            # floor to get out at
        self.lift_plan = None            # (task, stop floor) while walking to the lift
        self._lift_checked = None        # task already checked for a lift ride
        self.lift_rides = 0
        self.counterflow_time = 0.0

    @property
    def ascending(self):
        """Going up the stairs (for the counterflow rule)."""
        if self.carrying is not None or self.escorting is not None or self.task is None:
            return False
        kind, target = self.task
        if kind == "leave":
            return False
        cell = target.cell if kind in ("rescue", "recover") else target
        return cell[0] > self.cell[0] or (cell[0] == self.cell[0] and not self.on_level_cell())

    def leave_lift(self, cell):
        self.in_lift = None
        self.lift_stop = None
        self.lift_plan = None
        self.lift_rides += 1
        if cell is not None:
            self.cell = cell
            self.position = [float(cell[0]), float(cell[1]), float(cell[2])]
        self.path = []
        self.replan_timer = 0.0

    # ---- Phase II lift use -------------------------------------------
    def _task_cell(self):
        if self.task is None:
            return None
        kind, target = self.task
        if kind == "leave":
            return None
        return target.cell if kind in ("rescue", "recover") else target

    def _task_key(self):
        if self.task is None:
            return None
        kind, target = self.task
        return (kind, target if isinstance(target, tuple) else id(target))

    def _use_lift(self, dt, sim, brigade, speed):
        """Ride the firefighting lift to an upper floor. True while busy with it."""
        lifts = getattr(sim, "lifts", None)
        env, hazard = sim.environment, sim.hazard
        if lifts is None:
            return False
        if self.in_lift is not None:
            car = self.in_lift
            self.state = "Stuck in lift" if car.stuck else "In firefighting lift"
            self.spraying = None
            return True
        if self.lift_plan is not None:
            key, stop = self.lift_plan
            if key != self._task_key():
                # New task (the crew re-plans every second): keep going to the
                # lift as long as the work is still upstairs.
                target = self._task_cell()
                stop = lifts.ff_stop_floor(target[0]) if target is not None else 0
                self.lift_plan = (self._task_key(), stop) if stop >= 1 else None
                self._lift_checked = self._task_key()
            if self.lift_plan is None or not lifts.ff_available():
                self.lift_plan = None
                self.path = []
                return False
            lobby = lifts.ff_lobby(0)
            if self.cell == lobby or (self.cell[0] == 0 and self.on_level_cell() and
                                      abs(self.cell[1] - lobby[1]) + abs(self.cell[2] - lobby[2]) <= 1):
                if lifts.ff_ready_at_ground():
                    lifts.ff_board(self, stop)
                    self.state = "In firefighting lift"
                else:
                    self.state = "Waiting for lift"
                return True
            self.state = "To firefighting lift"
            self._goto(dt, env, hazard, [lobby], speed)
            return True

        # Decide once per task whether the lift is quicker than the stairs.
        if not int(sim.settings.get("ff_lift", 0)) or self.carrying is not None \
                or self.escorting is not None or self.task is None:
            return False
        key = self._task_key()
        if self._lift_checked == key:
            return False
        self._lift_checked = key
        target = self._task_cell()
        if target is None or target[0] < 1 or self.cell[0] != 0 or not self.on_level_cell():
            return False
        if not lifts.ff_available():
            return False
        stop = lifts.ff_stop_floor(target[0])
        if stop < 1:
            return False
        cost = self._cost(hazard)
        lobby0, lobby_up = lifts.ff_lobby(0), lifts.ff_lobby(stop)
        direct = astar(self.cell, [target], env, cost)
        to_lift = astar(self.cell, [lobby0], env, cost)
        from_lift = astar(lobby_up, [target], env, cost)
        if not direct or not to_lift or not from_lift:
            return False
        from simulation.elevators import LIFT_FLOOR_TIME, DOOR_TIME
        flights = getattr(env, "stair_flights", ())

        def walk(path):
            stairs = sum(1 for c in path if c in flights)
            return (len(path) - stairs) / speed + stairs / (speed * FF_STAIR_CLIMB_FACTOR)

        t_stairs = walk(direct)
        t_lift = (walk(to_lift) + walk(from_lift) + stop * LIFT_FLOOR_TIME
                  + 2 * DOOR_TIME + 3.0)
        if t_lift < 0.85 * t_stairs:
            self.lift_plan = (key, stop)
            self.path = []
            return True
        return False

    # -----------------------------------------------------------------
    def _cost(self, hazard):
        fire = getattr(hazard, "fire", set())

        def cost(cell):
            return FIRE_PATH_COST if cell in fire else 0.0

        return cost

    def _line_of_sight(self, env, a, b):
        """True if no wall lies on the straight line between two cells."""
        f, x0, y0 = a
        _, x1, y1 = b
        n = max(abs(x1 - x0), abs(y1 - y0))
        for i in range(1, n):
            t = i / n
            c = (f, int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)))
            if c in env.walls:
                return False
        return True

    def _suppress(self, dt, hazard, rng, env):
        """Interior hose stream: burning cells in reach and in sight."""
        self.spraying = None
        if not self.on_level_cell() or (self.role != "attack" and not self._hose_job
                                        and not self._blocked):
            return
        f, x, y = self.cell
        near = sorted(
            (c for c in getattr(hazard, "fire", ())
             if c[0] == f and abs(c[1] - x) + abs(c[2] - y) <= SUPPRESSION_RANGE),
            key=lambda c: abs(c[1] - x) + abs(c[2] - y))
        targets = []
        for c in near:
            if self._line_of_sight(env, self.cell, c):
                targets.append(c)
                if len(targets) >= SUPPRESSION_MAX_CELLS:
                    break
        if not targets:
            return
        if not getattr(self, "_water", True):
            self.waiting_water = True
            return                       # hose line not charged yet
        self.waiting_water = False
        self.spraying = targets[0]
        p = 1.0 - math.exp(-SUPPRESSION_RATE * self._capacity(hazard, targets[0], HOSE_CAPACITY_KW) * dt)
        for cell in targets:
            if rng.random() < p and hazard.suppress(cell):
                self.extinguished += 1

    def _capacity(self, hazard, cell, per_stream):
        """0..1: share of the room fire the streams on it can absorb."""
        if not hasattr(hazard, "room_hrr"):
            return 1.0
        q = hazard.room_hrr(cell)
        if q <= 0:
            return 1.0
        k = int(hazard.zone[cell])
        streams = max(1, getattr(self, "_hoses", {}).get(k, 1))
        return min(1.0, streams * per_stream / q)

    def _suppress_exterior(self, dt, hazard, rng):
        """Exterior stream from outside the building (any floor)."""
        self.spraying = None
        sx, sy = self.outside_pos
        fire = list(getattr(hazard, "fire", ()))
        in_reach = [c for c in fire if abs(c[1] - sx) + abs(c[2] - sy) <= EXTERIOR_REACH]
        if not in_reach:
            return False
        in_reach.sort(key=lambda c: abs(c[1] - sx) + abs(c[2] - sy))
        targets = in_reach[:EXTERIOR_MAX_CELLS]
        if not getattr(self, "_water", True):
            self.waiting_water = True
            return True
        self.waiting_water = False
        self.spraying = targets[0]
        p = 1.0 - math.exp(-EXTERIOR_RATE * self._capacity(hazard, targets[0], EXTERIOR_CAPACITY_KW) * dt)
        for cell in targets:
            if rng.random() < p and hazard.suppress(cell):
                self.extinguished += 1
        return True

    def _goto(self, dt, env, hazard, goals, speed, force_replan=False):
        """Plan (periodically) and move towards goal cells."""
        fire = getattr(hazard, "fire", set())
        self.replan_timer -= dt
        if (force_replan or not self.path or self.replan_timer <= 0) \
                and self.on_level_cell():
            # Earthquake: rescuers plan through jammed doors and debris -
            # they force or clear them when they get there.
            env.rescuer_pass = True
            try:
                self.path = astar(self.cell, goals, env, self._cost(hazard))
            finally:
                env.rescuer_pass = False
            self.replan_timer = TASK_INTERVAL
        if not self.path:
            return None
        nxt = normalize_cell(self.path[0])
        if nxt in fire:
            self._blocked = True           # spray the way clear first
            return "blocked_by_fire"
        self._blocked = False
        obstruction = hazard.obstruction(nxt) if hasattr(hazard, "obstruction") else None
        if obstruction is not None:
            need = FORCE_DOOR_TIME if obstruction == "door" else CLEAR_DEBRIS_TIME
            self.work_timer = getattr(self, "work_timer", 0.0) + dt
            self.state = "Forcing a jammed door" if obstruction == "door" else "Clearing debris"
            if self.work_timer >= need:
                hazard.clear(nxt)
                self.work_timer = 0.0
                self.forced += 1
            return "working"
        self.work_timer = 0.0
        return self.advance(dt, env, speed, None, (), goals)

    def _walk_outside(self, dt, speed):
        self.outside_progress += speed * dt
        pos, _ = _route_point(self.outside_route, self.outside_progress)
        self.outside_pos = pos
        return self.outside_progress >= _route_length(self.outside_route) - 1e-6

    def set_outside_route(self, route, purpose):
        self.outside_route = route
        self.outside_progress = 0.0
        self.outside_purpose = purpose

    # -----------------------------------------------------------------
    def update(self, dt, sim, brigade):
        env, hazard = sim.environment, sim.hazard
        self._water = brigade.water_on
        self._hoses = brigade.hoses_in_zone
        self.waiting_water = False
        # Earthquake aftershock: stop and take cover until it passes.
        if hasattr(hazard, "pfa"):
            g = hazard.pfa(self.cell[0]) if self.inside else hazard.ground_level()[0]
            self.covering = g >= 0.05
            if self.covering:
                self.state = "Taking cover (aftershock)"
                return
        if not self.inside:
            self._update_outside(dt, sim, brigade)
            return

        speed = RUN_SPEED if (self.running and brigade.mode == "rescue") else FIREFIGHTER_SPEED
        if self.in_lift is not None:
            self._use_lift(dt, sim, brigade, speed)
            return
        # Climbing in full gear is slow; people coming down the stair (counterflow)
        # slow a climbing crew further.
        if self.ascending and self.cell in getattr(env, "stair_flights", ()):
            speed *= FF_STAIR_CLIMB_FACTOR
            f, x, y = self.cell
            n = sum(1 for a in sim.agents
                    if not a.evacuated and not a.casualty and a.status == "evacuating"
                    and a.cell[0] == f and abs(a.cell[1] - x) + abs(a.cell[2] - y) <= 3)
            if n:
                speed *= max(0.6, 1.0 - 0.1 * n)
                self.counterflow_time += dt
        self._hose_job = self.task is not None and self.task[0] == "fire"
        self._suppress(dt, hazard, sim.rng, env)

        # ---- Carrying a person (alive) or a body out -----------------
        if self.carrying is not None:
            victim = self.carrying
            recovering = self.task is not None and self.task[0] == "recover"
            if victim.casualty and not recovering:
                victim.carried_by = None       # died on the way: leave for now
                self.carrying = None
                brigade.release(victim)
                brigade.found.add(victim.id)
            else:
                self.state = "Recovering" if recovering else "Carrying"
                exits = [normalize_cell(e) for e in env.exits]
                result = self._goto(dt, env, hazard, exits, speed * CARRY_SPEED_FACTOR)
                victim.position = list(self.position)
                victim.cell = self.cell
                if result == "goal" or self.cell in exits:
                    if recovering:
                        brigade.lay_out_body(victim)
                        self.recoveries += 1
                    else:
                        victim.in_chair = False
                        victim.mark_evacuated(self.cell, rescued=True)
                        sim.on_evacuated(victim)
                        self.rescues += 1
                    victim.carried_by = None
                    self.carrying = None
                    self.task = None
                    brigade.release(victim)
                    self.path = []
                return

        # ---- Escorting a trapped person -------------------------------
        if self.escorting is not None:
            victim = self.escorting
            if victim.evacuated or victim.casualty or victim.incapacitated:
                if victim.evacuated:
                    self.rescues += 1
                victim.escorted_by = None
                self.escorting = None
                brigade.release(victim)
                if victim.incapacitated and not victim.casualty:
                    self.task = ("rescue", victim)
                    brigade.claim(victim, self)
            else:
                self.state = "Escorting"
                dist = abs(victim.cell[1] - self.cell[1]) + abs(victim.cell[2] - self.cell[2])
                if victim.cell[0] != self.cell[0] or dist > 1:
                    self._goto(dt, env, hazard, [victim.cell], speed)
                return

        # ---- Choose a task ------------------------------------------
        self.task_timer -= dt
        if self.task_timer <= 0 or self.task is None or not self._task_valid(sim, brigade):
            self.task_timer = TASK_INTERVAL
            brigade.assign(self, sim)

        if self.task is None:
            self.state = "Standby"
            return

        if self._use_lift(dt, sim, brigade, speed):
            return

        kind, target = self.task
        if kind in ("rescue", "recover"):
            victim = target
            same_floor = victim.cell[0] == self.cell[0]
            dist = abs(victim.cell[1] - self.cell[1]) + abs(victim.cell[2] - self.cell[2])
            if same_floor and dist <= 1 and self.on_level_cell():
                if kind == "recover":
                    victim.carried_by = self
                    self.carrying = victim
                    self.state = "Recovering"
                    victim.cell = self.cell           # picked up: same cell from now on
                    victim.position = list(self.position)
                    return
                elif getattr(victim, "pinned", False):
                    # Trapped under debris: free them first.
                    self.work_timer = getattr(self, "work_timer", 0.0) + dt
                    self.state = "Freeing a trapped person"
                    if self.work_timer >= EXTRICATE_TIME:
                        self.work_timer = 0.0
                        walks = victim.freed()
                        brigade.events.append(
                            f"Rescue team freed occupant {victim.id} from under the debris"
                            + (" - able to walk out with a rescuer" if walks
                               else " - injured, carried out"))
                    return
                elif victim.incapacitated or victim.awaiting_rescue:
                    victim.carried_by = self
                    # A wheelchair user at a landing goes down in an evacuation chair.
                    victim.in_chair = victim.mobility_impaired and not victim.incapacitated
                    victim.awaiting_rescue = False
                    victim.status = "incapacitated" if victim.incapacitated else "evacuating"
                    self.carrying = victim
                    self.task = None
                    self.state = "Carrying"
                    victim.cell = self.cell
                    victim.position = list(self.position)
                    return
                else:
                    victim.escorted_by = self
                    victim.path = []
                    victim.replan_timer = 0.0
                    self.escorting = victim
                    self.task = None
                    self.state = "Escorting"
                self.path = []
                return
            self.state = "Rescuing" if kind == "rescue" else "To casualty"
            self._goto(dt, env, hazard, [victim.cell], speed)
        elif kind == "fire":
            cell = target
            f, x, y = self.cell
            if cell[0] == f and abs(cell[1] - x) + abs(cell[2] - y) <= SUPPRESSION_RANGE \
                    and self.on_level_cell() and self._line_of_sight(env, self.cell, cell):
                self.state = "Extinguishing"
                return
            self.state = "Attacking fire"
            goals = [n for n in env.neighbors(cell) if n not in hazard.fire] or [cell]
            self._goto(dt, env, hazard, goals, speed)
        elif kind == "search":
            self.state = "Searching"
            self._goto(dt, env, hazard, [target], speed)
        elif kind == "leave":
            self.state = "Leaving"
            exits = [normalize_cell(e) for e in env.exits]
            result = self._goto(dt, env, hazard, exits, speed)
            if result == "goal" or self.cell in exits:
                self.inside = False
                start = (self.cell[1] + (-1.2 if self.cell[1] == 0 else 1.2), self.cell[2])
                self.set_outside_route(
                    brigade.outside_route(start, self.truck.pos), "return")
                self.outside_pos = start

    def _update_outside(self, dt, sim, brigade):
        if self.support:
            self._update_support(dt, brigade)
            return
        if self.done:
            return
        if self.outside_purpose == "return":
            self.state = "Returning"
            if self._walk_outside(dt, OUTSIDE_WALK_SPEED):
                self.done = True
                self.state = "Back at truck"
            return

        # Decide whether to go in or work from outside.
        want_inside = brigade.may_enter(self)
        if want_inside and self.outside_purpose != "enter":
            self.entry_exit = brigade.nearest_entrance(self.outside_pos)
            door = (self.entry_exit[1], self.entry_exit[2])
            self.running = self.rescue_team and brigade.mode == "rescue"
            self.set_outside_route(brigade.outside_route(self.outside_pos, door), "enter")
        elif not want_inside and self.outside_purpose != "exterior":
            self.exterior_spot = brigade.exterior_spot(self)
            self.set_outside_route(
                brigade.outside_route(self.outside_pos, self.exterior_spot), "exterior")

        if self.outside_purpose == "enter":
            self.state = "Running in" if self.running else "Entering"
            if self._walk_outside(dt, RUN_SPEED if self.running else OUTSIDE_WALK_SPEED):
                e = self.entry_exit
                self.inside = True
                self.cell = e
                self.position = [float(e[0]), float(e[1]), float(e[2])]
                self.path = []
                self.spraying = None
            return

        # Exterior attack.
        arrived = self._walk_outside(dt, OUTSIDE_WALK_SPEED)
        if not arrived:
            self.state = "To hose position"
            self.spraying = None
            return
        self.state = "Exterior attack"
        working = self._suppress_exterior(dt, sim.hazard, sim.rng)
        self.reposition_timer -= dt
        if not working and self.reposition_timer <= 0 and sim.hazard.fire:
            self.reposition_timer = 6.0
            spot = brigade.exterior_spot(self)
            if spot != self.exterior_spot:
                self.exterior_spot = spot
                self.set_outside_route(brigade.outside_route(self.outside_pos, spot), "exterior")

    def _update_support(self, dt, brigade):
        """Incident commander and pump operator: stay at their posts."""
        tx, ty = self.truck.pos
        env = brigade.sim.environment
        cx, cy = env.width / 2.0, env.height / 2.0
        dx, dy = cx - tx, cy - ty
        d = math.hypot(dx, dy) or 1.0
        if self.role == "command":
            post = (tx + dx / d * 4.0, ty + dy / d * 4.0)
        else:
            post = (tx - dy / d * 2.2, ty + dx / d * 2.2)   # beside the pump panel
        if self.outside_purpose != "post":
            self.set_outside_route(brigade.outside_route(tuple(self.outside_pos), post), "post")
        if self._walk_outside(dt, OUTSIDE_WALK_SPEED):
            workers_done = all(o.done for o in brigade.firefighters if not o.support)
            if brigade.all_clear and workers_done:
                self.state = "Back at truck"
                self.done = True
            else:
                self.state = "Command" if self.role == "command" else "Pump"
        else:
            self.state = "To post"

    def _task_valid(self, sim, brigade):
        kind, target = self.task
        if kind == "rescue":
            return target.needs_rescue and target.carried_by is None
        if kind == "recover":
            return target.casualty and not target.recovered and target.carried_by is None
        if kind == "fire":
            return target in getattr(sim.hazard, "fire", ())
        if kind == "search":
            return target not in brigade.searched
        return True


# =====================================================================
# AERIAL LADDER TRUCK
# =====================================================================
# Modelling assumptions (for the report):
# * The ladder truck comes about 10 s after the second fire truck and
#   waits on the street in front of the building.
# * It rescues people on the upper floors who need rescue (trapped by fire,
#   waiting at a stair landing, or collapsed) and are within LADDER_REACH
#   cells of a window - and whom no interior crew has already taken on.
# * The truck drives across the lawn to a spot LADDER_OFFSET cells from the
#   wall under that window, sets up its outriggers, raises the ladder, a
#   firefighter climbs up, helps the person to the window (or drags them if
#   they cannot move), and both climb down. Times below are assumptions
#   compressed to the model's time scale.
LADDER_REACH = 7                  # cells a person is helped to the window
LADDER_OFFSET = 5.0               # truck distance from the wall (cells)
LADDER_STAGING = (-2.0, 30.5)     # waiting position on the main street
LADDER_DRIVE_SPEED = 5.0          # cells/s on the lawn
LADDER_SETUP_TIME = 6.0           # s, outriggers
LADDER_RAISE_TIME = 8.0           # s, ladder up (or down)
LADDER_CLIMB_TIME = 5.0           # s per climb, up or down
LADDER_HELP_SPEED = 1.0           # cells/s, person helped/dragged to the window


class AerialLadder:
    def __init__(self, brigade, arrival_time):
        self.brigade = brigade
        sx, sy = LADDER_STAGING
        route = [(ROAD_START_X, AVENUE_START_Y), (ROAD_START_X, ROAD_Y),
                 (sx, ROAD_Y), (sx, sy)]
        self.vehicle = Vehicle("ladder", route, arrival_time)
        self.phase = "en route"
        self.timer = 0.0
        self.ext = 0.0                  # ladder extension 0..1
        self.climber = None             # 0..1 along the ladder, None = at truck
        self.victim = None
        self.victim_u = None            # victim on the ladder (0..1)
        self.window = None              # (floor, wx, wy) wall cell
        self.inside = None              # (floor, x, y) cell inside the window
        self.base = None                # truck position under the window
        self.route = []
        self.help_path = []
        self.rescues = 0
        self.events = []

    @property
    def pos(self):
        return self.vehicle.pos

    # ---- target selection -------------------------------------------
    def _windows(self, env, cell):
        """Window (perimeter wall cells) next to walkable cells, nearest first."""
        f, x, y = cell
        W, H = env.width, env.height
        out = []
        for wx in range(1, W - 1):
            for wy, iy in ((0, 1), (H - 1, H - 2)):
                out.append(((f, wx, wy), (f, wx, iy)))
        for wy in range(1, H - 1):
            for wx, ix in ((0, 1), (W - 1, W - 2)):
                out.append(((f, wx, wy), (f, ix, wy)))
        good = [(w, i) for w, i in out
                if env.is_walkable(i) and i not in env.staircases]
        good.sort(key=lambda wi: abs(wi[1][1] - x) + abs(wi[1][2] - y))
        return good[:6]

    def _choose(self, sim):
        env = sim.environment
        hazard = sim.hazard
        fire = getattr(hazard, "fire", set())
        brigade = self.brigade

        def cost(c):
            return math.inf if c in fire else 0.0
        best = None
        for a in sim.agents:
            if (a.evacuated or a.casualty or a.carried_by is not None
                    or a.escorted_by is not None or a.cell[0] < 1
                    or not a.needs_rescue or a.id in brigade.claims
                    or not a.on_level_cell()):
                continue
            for window, inside in self._windows(env, a.cell):
                if abs(inside[1] - a.cell[1]) + abs(inside[2] - a.cell[2]) > LADDER_REACH:
                    continue
                path = [] if inside == a.cell else astar(a.cell, [inside], env, cost)
                if inside != a.cell and (not path or len(path) > LADDER_REACH):
                    continue
                score = len(path)
                if best is None or score < best[0]:
                    best = (score, a, window, inside, path)
                break
        return best

    def _base_for(self, env, window):
        """Truck position under the window: LADDER_OFFSET cells out from the
        wall, shifted along the wall if another vehicle is parked there
        (the ladder then reaches the window at an angle)."""
        f, wx, wy = window
        if wx == 0:
            out, along = (-LADDER_OFFSET, float(wy)), (0.0, 1.0)
        elif wx == env.width - 1:
            out, along = (env.width - 1 + LADDER_OFFSET, float(wy)), (0.0, 1.0)
        elif wy == 0:
            out, along = (float(wx), -LADDER_OFFSET), (1.0, 0.0)
        else:
            out, along = (float(wx), env.height - 1 + LADDER_OFFSET), (1.0, 0.0)
        others = [t.pos for t in self.brigade.trucks if t.visible]
        ems = getattr(self.brigade.sim, "ems", None)
        if ems is not None:
            others += [a.vehicle.pos for a in ems.ambulances if a.vehicle.visible]
        for shift in (0.0, -7.0, 7.0, -11.0, 11.0, -15.0, 15.0):
            p = (out[0] + along[0] * shift, out[1] + along[1] * shift)
            # Stay alongside the building.
            if along[1] and not (-1.0 <= p[1] <= env.height):
                continue
            if along[0] and not (-1.0 <= p[0] <= env.width):
                continue
            if all(math.hypot(p[0] - o[0], p[1] - o[1]) > 7.5 for o in others):
                return p, along
        return out, along

    def _release(self):
        if self.victim is not None:
            if self.victim.carried_by is self:
                self.victim.carried_by = None
            self.brigade.release(self.victim)
        self.victim = None
        self.victim_u = None
        self.help_path = []

    # ---- update -------------------------------------------------------
    def update(self, dt, sim):
        t = sim.elapsed
        v = self.vehicle
        if self.phase == "en route":
            v.update(t)
            if v.arrived:
                self.phase = "staged"
                self.events.append("Aerial ladder truck on scene")
            return
        env = sim.environment
        victim = self.victim
        if victim is not None and victim.casualty and self.phase in ("moving", "setup",
                                                                      "raising", "climbing",
                                                                      "helping"):
            self.events.append(f"Ladder rescue of occupant {victim.id} abandoned (died)")
            self._release()
            self.phase = "lowering" if self.ext > 0 else "staged"
            self.climber = None

        if self.phase in ("staged", "ready"):
            pick = self._choose(sim)
            if pick is None:
                if self.phase == "ready":
                    self.phase = "lowering"
                return
            _, a, window, inside, path = pick
            if self.ext > 0 and self._base_for(env, window)[0] != self.base:
                self.phase = "lowering"        # lower first, then move
                return
            self.victim, self.window, self.inside = a, window, inside
            self.help_path = list(path)
            self.brigade.claim(a, self)
            base, heading = self._base_for(env, window)
            if self.base is not None and math.hypot(base[0] - self.base[0],
                                                    base[1] - self.base[1]) < 0.5:
                self.phase = "raising"
            else:
                self.base = base
                self._heading = heading
                self.route = outside_route(env, tuple(v.pos), base)[1:] or [base]
                self.phase = "moving"
            self.events.append(f"Aerial ladder sent to occupant {a.id} "
                               f"(floor {window[0] + 1} window)")
            return

        if self.phase == "moving":
            step = LADDER_DRIVE_SPEED * dt
            while step > 1e-9 and self.route:
                tx, ty = self.route[0]
                dx, dy = tx - v.pos[0], ty - v.pos[1]
                d = math.hypot(dx, dy)
                if d > 1e-6:
                    v.heading = (dx, dy)
                if d <= step:
                    v.pos = (tx, ty)
                    step -= d
                    self.route.pop(0)
                else:
                    v.pos = (v.pos[0] + dx / d * step, v.pos[1] + dy / d * step)
                    step = 0.0
            if not self.route:
                v.heading = self._heading
                self.phase = "setup"
                self.timer = LADDER_SETUP_TIME
            return
        if self.phase == "setup":
            self.timer -= dt
            if self.timer <= 0:
                self.phase = "raising"
            return
        if self.phase == "raising":
            self.ext = min(1.0, self.ext + dt / LADDER_RAISE_TIME)
            if self.ext >= 1.0:
                self.phase = "climbing"
                self.climber = 0.0
            return
        if self.phase == "climbing":
            self.climber = min(1.0, self.climber + dt / LADDER_CLIMB_TIME)
            if self.climber >= 1.0:
                # The person may have moved while the ladder was set up:
                # plan the way to the window from where they are now.
                fire = getattr(sim.hazard, "fire", set())
                start = victim.logical_cell() if hasattr(victim, "logical_cell") else victim.cell
                path = [] if start == self.inside else astar(
                    start, [self.inside], env, lambda c: math.inf if c in fire else 0.0)
                if (start != self.inside and not path) or not victim.on_level_cell():
                    self.events.append(f"Ladder could not reach occupant {victim.id}")
                    self._release()
                    self.climber = None
                    self.phase = "lowering"
                    return
                victim.cell = start
                victim.position = [float(start[0]), float(start[1]), float(start[2])]
                self.help_path = list(path)
                self.phase = "helping"
                victim.carried_by = self
                victim.path = []
            return
        if self.phase == "helping":
            # Help (or drag) the person along the short path to the window.
            step = LADDER_HELP_SPEED * dt
            while step > 1e-9 and self.help_path:
                target = self.help_path[0]
                d = math.hypot(target[1] - victim.position[1], target[2] - victim.position[2])
                if d <= step:
                    victim.position = [float(target[0]), float(target[1]), float(target[2])]
                    victim.cell = target
                    step -= d
                    self.help_path.pop(0)
                else:
                    victim.position[1] += (target[1] - victim.position[1]) / d * step
                    victim.position[2] += (target[2] - victim.position[2]) / d * step
                    step = 0.0
            if not self.help_path:
                self.phase = "descending"
                self.victim_u = 1.0
            return
        if self.phase == "descending":
            self.climber = max(0.0, self.climber - dt / LADDER_CLIMB_TIME)
            self.victim_u = self.climber
            if self.climber <= 0.0:
                floor = self.window[0]
                victim.mark_evacuated(self.inside, rescued=True)
                victim.carried_by = None
                sim.on_evacuated(victim)
                victim.outside_pos = [self.base[0] + 1.5, self.base[1] + 1.0]
                if victim.treatment_state == "at exit":
                    victim.outside_goal = tuple(victim.outside_pos)
                self.brigade.release(victim)
                self.rescues += 1
                self.events.append(f"Aerial ladder rescued occupant {victim.id} "
                                   f"from a floor {floor + 1} window")
                self.victim = None
                self.victim_u = None
                self.climber = None
                pick = self._choose(sim)
                if pick is not None and self._base_for(env, pick[2])[0] == self.base:
                    self.phase = "ready"        # next person at the same window
                else:
                    self.phase = "lowering"
            return
        if self.phase == "lowering":
            self.ext = max(0.0, self.ext - dt / LADDER_RAISE_TIME)
            if self.ext <= 0.0:
                self.phase = "staged"
            return

    def status(self):
        return {"en route": "driving to the scene", "staged": "standing by",
                "ready": "ready at the window", "moving": "moving into position",
                "setup": "setting up outriggers", "raising": "raising the ladder",
                "climbing": "firefighter climbing", "helping": "bringing a person to the window",
                "descending": "climbing down with a person",
                "lowering": "lowering the ladder"}.get(self.phase, self.phase)


class FireBrigade:
    """Dispatch, vehicles, incident command, search and task allocation."""

    MODE_TEXT = {
        "offensive": "OFFENSIVE - interior attack",
        "defensive": "DEFENSIVE - attacking from outside",
        "rescue": "RESCUE - team inside, others attacking from outside",
    }

    def __init__(self, sim, firefighters, response_time, variability=0.0):
        self.sim = sim
        env = sim.environment
        rng = sim.rng
        # Earthquake: the same crews act as an urban search & rescue team
        # (and fight a fire if one breaks out after the quake).
        self.quake = getattr(sim, "scenario", "Fire") == "Earthquake"
        self.unit = "Search & rescue team" if self.quake else "Fire brigade"
        self.count = int(firefighters)
        self.response_time = float(response_time)
        self.alarm_time = float(sim.settings["alarm_delay"])
        factor = math.exp(rng.gauss(0.0, float(variability))) if variability > 0 else 1.0
        self.travel_time = self.response_time * factor
        # Earthquake: nobody is sent until someone reports a fire, trapped,
        # missing or dead people (see dispatch()); the whole city calls at
        # once, so the response is slower.
        self.dispatched = not self.quake
        self.rescue_only = False
        self.dispatch_reason = None
        if self.quake:
            self.alarm_time = math.inf
            self.travel_time *= QUAKE_RESPONSE_FACTOR
        self.arrival_time = self.alarm_time + self.travel_time
        self.claims = {}               # occupant id -> firefighter
        self.firefighters = []
        self.rescued = 0
        self.found = set()             # occupants a firefighter has located
        self.water_time = None         # when the hose lines were charged
        self.hoses_in_zone = {}        # room -> streams working on it
        self.left_reported = set()     # deceased logged as left in place
        self.holding_started = None    # screened holding area for the deceased:
        self.holding_ready = False     # set up only once a death is confirmed
        self.recovered = 0
        self.mode = None
        self.mode_since = None
        self._size_up_timer = 0.0
        self.events = []               # messages for the event log
        self._announced = set()

        open_sides = {("West" if e[1] == 0 else "East") for e in env.exits}
        spots = []
        if "West" in open_sides:
            spots.append(TRUCK_SPOTS[0])
        if "East" in open_sides:
            spots.append(TRUCK_SPOTS[1])
        spots.append(TRUCK_SPOTS[2])
        n_trucks = max(1, min(len(spots), math.ceil(self.count / FIREFIGHTERS_PER_TRUCK)))
        self.roles = self.role_plan(self.count)
        # Crew of each truck: consecutive groups of FIREFIGHTERS_PER_TRUCK
        # (any extra firefighters ride on the last truck).
        self.crews = [[] for _ in range(n_trucks)]
        for n in range(self.count):
            self.crews[min(n // FIREFIGHTERS_PER_TRUCK, n_trucks - 1)].append(n)

        self.trucks = []
        arrival = self.arrival_time
        for i in range(n_trucks):
            sx, sy = spots[i]
            route = [(ROAD_START_X, AVENUE_START_Y), (ROAD_START_X, ROAD_Y),
                     (sx, ROAD_Y), (sx, sy)]
            if sy >= ROAD_Y - 1:
                route = route[:3]
            self.trucks.append(Vehicle("truck", route, arrival))
            arrival += rng.uniform(*SECOND_TRUCK_DELAY)
        self._truck_gaps = [self.trucks[i].arrival_time - self.trucks[0].arrival_time
                            if not self.quake else rng.uniform(*SECOND_TRUCK_DELAY) * i
                            for i in range(len(self.trucks))]
        self.ladder = None
        if int(sim.settings.get("ladder_truck", 0)) and not self.quake:
            ref = self.trucks[1] if len(self.trucks) > 1 else self.trucks[0]
            self.ladder = AerialLadder(self, ref.arrival_time + 10.0)
        self._spawned = set()
        self._build_search_points()
        self.searched = set()
        self.search_claims = {}
        self.secondary_done = False
        self.all_clear = False
        self.status = "Waiting for alarm"

    @staticmethod
    def role_plan(count):
        """Roles in seating order: first truck = engine (command, pump, hose
        crew), second truck = search & rescue. Small crews fill hose and
        search first."""
        if count <= 0:
            return []
        workers = ["attack", "attack", "search", "search",
                   "attack", "search", "attack", "search"]
        specials = []
        if count >= 5:
            specials.append("command")
        if count >= 6:
            specials.append("pump")
        n_work = count - len(specials)
        work = [workers[i % len(workers)] for i in range(n_work)]
        hose = [r for r in work if r == "attack"]
        search = [r for r in work if r == "search"]
        if count < 5:
            return work
        # Engine: command, pump, then hose crew; then search & rescue crew.
        first = specials + hose[:FIREFIGHTERS_PER_TRUCK - len(specials)]
        rest = search + hose[FIREFIGHTERS_PER_TRUCK - len(specials):]
        return first + rest

    def unaccounted(self):
        """Occupants missing from the fire warden's headcount."""
        return [a for a in self.sim.agents if not a.evacuated and not a.recovered]

    def _event(self, key, text):
        if key not in self._announced:
            self._announced.add(key)
            self.events.append(text)

    def pop_events(self):
        events, self.events = self.events, []
        return events

    # -----------------------------------------------------------------
    # OUTSIDE GEOMETRY
    # -----------------------------------------------------------------
    def outside_route(self, a, b):
        """Waypoints from a to b walking around the building footprint."""
        return outside_route(self.sim.environment, a, b)

    def nearest_entrance(self, pos):
        exits = [normalize_cell(e) for e in self.sim.environment.exits]
        return min(exits, key=lambda e: math.hypot(e[1] - pos[0], e[2] - pos[1]))

    def exterior_spot(self, ff):
        """Hose position outside the wall nearest the fire, spread out."""
        env = self.sim.environment
        W, H = env.width, env.height
        fire = list(getattr(self.sim.hazard, "fire", ()))
        if not fire:
            return ff.outside_pos
        taken = [o.exterior_spot for o in self.firefighters
                 if o is not ff and not o.inside and o.exterior_spot is not None
                 and o.outside_purpose == "exterior"]
        candidates = []
        for c in sorted(fire, key=lambda c: min(c[1], W - 1 - c[1], c[2], H - 1 - c[2]))[:40]:
            _, x, y = c
            d = {"W": x, "E": W - 1 - x, "N": y, "S": H - 1 - y}
            side = min(d, key=d.get)
            spot = {"W": (-2.0, float(y)), "E": (W + 1.0, float(y)),
                    "N": (float(x), -2.0), "S": (float(x), H + 1.0)}[side]
            candidates.append(spot)

        def score(spot):
            covered = sum(1 for c in fire
                          if abs(c[1] - spot[0]) + abs(c[2] - spot[1]) <= EXTERIOR_REACH)
            crowd = sum(1 for t in taken if math.hypot(t[0] - spot[0], t[1] - spot[1]) < 5)
            return covered - 15 * crowd

        return max(candidates, key=score) if candidates else ff.outside_pos

    def route_to_truck(self, exit_cell, truck):
        start = (exit_cell[1], exit_cell[2])
        return self.outside_route(start, truck.pos)

    def lay_out_body(self, victim):
        """Recovered body: laid out in the screened holding area."""
        victim.recovered = True
        n = self.recovered
        self.recovered += 1
        victim.outside_pos = holding_spot(n)
        victim.outside_goal = None

    # -----------------------------------------------------------------
    # INCIDENT COMMAND
    # -----------------------------------------------------------------
    def known_living_victims(self):
        return [a for a in self.sim.agents
                if a.needs_rescue and self.known(a)
                and a.carried_by is None and a.escorted_by is None]

    def _size_up(self, t):
        fire_n = len(getattr(self.sim.hazard, "fire", ()))
        missing = len(self.unaccounted())
        trapped = bool(self.known_living_victims()) or missing > 0
        if missing:
            self._event("missing", f"Fire warden headcount: {missing} occupant(s) "
                                   "unaccounted for")
        if self.mode is None and self.quake and fire_n < BIG_FIRE:
            self._set_mode("offensive", t,
                           "Size-up: building damage checked - search & rescue teams entering"
                           + (f" (fire: {fire_n} cells)" if fire_n else ""))
            return
        if self.mode is None:
            if fire_n < BIG_FIRE:
                self._set_mode("offensive", t,
                               f"Size-up: fire small ({fire_n} cells) - interior attack")
            elif trapped:
                self._set_mode("rescue", t,
                               f"Size-up: large fire ({fire_n} cells) with people inside "
                               "- search & rescue crew running in, hose crew attacks "
                               "from outside")
            else:
                self._set_mode("defensive", t,
                               f"Size-up: large fire ({fire_n} cells) - too dangerous to "
                               "enter, attacking from outside")
            return
        if self.mode in ("defensive", "rescue"):
            if fire_n <= SAFE_ENTRY:
                self._set_mode("offensive", t,
                               f"Fire knocked down ({fire_n} cells) - crews entering")
            elif t - self.mode_since > DEFENSIVE_MAX:
                self._set_mode("offensive", t,
                               "Exterior attack time limit reached - crews entering")
            elif self.mode == "defensive" and trapped:
                self._set_mode("rescue", t,
                               "People reported trapped - rescue team running in")

    def _set_mode(self, mode, t, text):
        self.mode = mode
        self.mode_since = t
        self.events.append(text)

    def may_enter(self, ff):
        if ff.support:
            return False
        if self.mode == "offensive":
            return True
        return self.mode == "rescue" and ff.role == "search"

    # -----------------------------------------------------------------
    # SEARCH PLAN
    # -----------------------------------------------------------------
    def _build_search_points(self):
        """One or two points per room, corridor sections and stair landings."""
        env = self.sim.environment
        reachable = env.reachable_from_exits()
        self.point_room = {}

        def nearest_open(f, x, y):
            for r in range(0, 5):
                for dx in range(-r, r + 1):
                    for dy in range(-r, r + 1):
                        c = (f, x + dx, y + dy)
                        if c in reachable and c not in env.stair_flights:
                            return c
            return None

        for (f, name), (x0, y0, x1, y1) in env.rooms.items():
            if "stair" in name.lower():
                spots = [(x0, (y0 + y1) // 2)]
            elif (x1 - x0 + 1) * (y1 - y0 + 1) > 60:
                if x1 - x0 >= y1 - y0:
                    spots = [(x0 + (x1 - x0) // 4, (y0 + y1) // 2),
                             (x1 - (x1 - x0) // 4, (y0 + y1) // 2)]
                else:
                    spots = [((x0 + x1) // 2, y0 + (y1 - y0) // 4),
                             ((x0 + x1) // 2, y1 - (y1 - y0) // 4)]
            else:
                spots = [((x0 + x1) // 2, (y0 + y1) // 2)]
            for x, y in spots:
                c = nearest_open(f, x, y)
                if c:
                    self.point_room[c] = name
        for f in range(env.floors):
            for x in range(4, env.width - 2, 8):
                c = nearest_open(f, x, 11)
                if c:
                    self.point_room.setdefault(c, None)
        origin = getattr(self.sim.hazard, "origin", (0, 0, 0))
        f0 = origin[0]
        if self.quake:
            top = env.floors - 1

            def quake_rank(f):
                return top - f        # upper floors shook hardest: search them first
            self.search_points = sorted(self.point_room)
            self.floor_rank = quake_rank
            return

        def floor_rank(f):
            if f == f0:
                return 0
            if f == f0 + 1:
                return 1
            return 2 + abs(f - f0)

        self.search_points = sorted(self.point_room)
        self.floor_rank = floor_rank

    # -----------------------------------------------------------------
    # TASKS
    # -----------------------------------------------------------------
    def claim(self, victim, ff):
        self.claims[victim.id] = ff

    def release(self, victim):
        self.claims.pop(victim.id, None)

    def known(self, occupant):
        """Location known: called for help, or seen by a firefighter."""
        return (occupant.awaiting_rescue or occupant.status == "trapped"
                or occupant.id in self.found)

    def assign(self, ff, sim):
        """Living people, fire (attack crew), search, fire, bodies, leave."""
        if ff.task and ff.task[0] in ("rescue", "recover"):
            self.release(ff.task[1])
        if ff.task and ff.task[0] == "search":
            self.search_claims.pop(ff.task[1], None)
        ff.task = None
        f, x, y = ff.cell

        def distance(cell):
            return abs(cell[1] - x) + abs(cell[2] - y) + 25 * abs(cell[0] - f)

        def free(a):
            return a.id not in self.claims or self.claims[a.id] is ff

        fire = getattr(sim.hazard, "fire", ())
        # The hose crew stays on the fire; rescue is the search crew's job
        # (the hose crew only rescues when no search crew is inside).
        search_inside = any(o.inside and o.role == "search" for o in self.firefighters)
        if ff.role == "attack" and fire:
            ff.task = ("fire", min(fire, key=distance))
            return

        living = [a for a in self.known_living_victims() if free(a)]
        if living and (ff.role == "search" or not search_inside):
            victim = min(living, key=lambda a: distance(a.cell))
            ff.task = ("rescue", victim)
            self.claim(victim, ff)
            return

        open_points = [p for p in self.search_points
                       if p not in self.searched
                       and (p not in self.search_claims or self.search_claims[p] is ff)]
        if open_points:
            # Spread the crew over floors: a floor already being searched
            # by others is less attractive.
            busy = {}
            for other in self.firefighters:
                if other is not ff and other.task and other.task[0] == "search":
                    busy[other.task[1][0]] = busy.get(other.task[1][0], 0) + 1
            point = min(open_points,
                        key=lambda p: (self.floor_rank(p[0]) * 15 + busy.get(p[0], 0) * 18
                                       + distance(p)))
            ff.task = ("search", point)
            self.search_claims[point] = ff
            return

        leave = int(sim.settings.get("leave_bodies", 0))
        bodies = [] if (leave or not self.holding_ready) else [
            a for a in sim.agents
            if a.casualty and not a.recovered and a.carried_by is None
            and a.id in self.found and free(a)]
        # Search crew: recover the casualties it found before helping on the
        # fire; hose crew (fire out): help recover.
        if bodies and (ff.role == "search" or not fire):
            body = min(bodies, key=lambda a: distance(a.cell))
            ff.task = ("recover", body)
            self.claim(body, ff)
            return

        if fire:
            # Search finished: the crew is reassigned to the fire attack.
            ff.task = ("fire", min(fire, key=distance))
            return

        if self.all_clear:
            ff.task = ("leave", None)

    # -----------------------------------------------------------------
    # UPDATE
    # -----------------------------------------------------------------
    @property
    def water_on(self):
        return self.water_time is not None and self.sim.elapsed >= self.water_time

    def dispatch(self, t, reason, rescue_only):
        """Earthquake: a report came in - send the team now."""
        if self.dispatched:
            return
        self.dispatched = True
        self.rescue_only = rescue_only
        self.dispatch_reason = reason
        self.unit = "Search & rescue team" if rescue_only else "Fire brigade (fire and rescue)"
        self.alarm_time = t
        self.arrival_time = t + self.travel_time
        for i, truck in enumerate(self.trucks):
            self.trucks[i] = Vehicle("truck", truck.route, self.arrival_time + self._truck_gaps[i])
        if int(self.sim.settings.get("ladder_truck", 0)):
            ref = self.trucks[1] if len(self.trucks) > 1 else self.trucks[0]
            self.ladder = AerialLadder(self, ref.arrival_time + 10.0)

    def fire_reported(self, t):
        """Earthquake: a fire broke out after the rescue team was sent. The
        trucks still on their way come as fire engines."""
        self.rescue_only = False
        self.unit = "Fire brigade (fire and rescue)"
        for truck in self.trucks:
            if not truck.arrived:
                truck.fire_engine = True
        on_scene = self.trucks[0].arrived
        self.events.append("Fire reported - " + ("the rescue team on scene fights it; "
                                                 if on_scene else "")
                           + "trucks still on their way come as fire engines")

    def update(self, dt):
        sim = self.sim
        t = sim.elapsed
        for truck in self.trucks:
            truck.update(t)
        if not self.dispatched:
            self.status = "No call for help yet"
            return

        if t >= self.alarm_time:
            self._event("dispatch", f"{self.unit} dispatched"
                        + (f" ({self.dispatch_reason})" if self.dispatch_reason else "")
                        + f" - arrives in about {self.arrival_time - t:.0f} s")
        # Water supply: pump running and lines charged.
        if self.water_time is None and self.trucks[0].arrived:
            pump = next((f for f in self.firefighters if f.role == "pump"), None)
            if pump is not None and pump.state == "Pump":
                self.water_time = t + PUMP_PRIME_TIME
            elif pump is None:
                self.water_time = self.trucks[0].arrival_time + TANK_WATER_DELAY
        if self.water_on and (not self.quake or getattr(sim.hazard, "fire", ())):
            self._event("water", "Pump running: hose lines charged - water on")
        zones = {}
        h = sim.hazard
        for f in self.firefighters:
            if f.spraying is not None and hasattr(h, "zone"):
                k = int(h.zone[tuple(f.spraying)])
                zones[k] = zones.get(k, 0) + 1
        self.hoses_in_zone = zones

        if self.trucks[0].arrived:
            self._event("arrive", "Rescue trucks on scene" if self.rescue_only
                        else "Fire and rescue trucks on scene" if self.quake
                        else "First fire truck on scene")
            self._size_up_timer -= dt
            if self._size_up_timer <= 0:
                self._size_up_timer = SIZE_UP_INTERVAL
                self._size_up(t)

        # Deploy firefighters from parked trucks, one every 1.5 s.
        for i, truck in enumerate(self.trucks):
            if not truck.arrived:
                continue
            for k, n in enumerate(self.crews[i]):
                if n not in self._spawned and t >= truck.arrival_time + 2.0 + 1.5 * k:
                    self.firefighters.append(
                        Firefighter(n + 1, truck, self.roles[n], truck.pos))
                    self._spawned.add(n)

        for ff in self.firefighters:
            ff.update(dt, sim, self)
        if self.ladder is not None:
            self.ladder.update(dt, sim)
            self.events.extend(self.ladder.events)
            self.ladder.events = []

        self._observe(sim)
        self.rescued = sum(a.rescued for a in sim.agents)
        fire = getattr(sim.hazard, "fire", ())

        if self.on_scene:
            self._event("inside", "Rescue team entered the building" if self.quake
                        else "Firefighters entered the building")
        if self.firefighters and not fire and self.extinguished:
            self._event("out", "Fire extinguished")
        primary_done = bool(self.search_points) and len(self.searched) >= len(self.search_points)
        if primary_done and not fire:
            self._event("primary", "Primary search complete")
            # Secondary search: confirm the location of anyone still inside.
            for a in sim.agents:
                if not a.evacuated and not a.recovered:
                    self.found.add(a.id)
            self.secondary_done = True
        leave = int(sim.settings.get("leave_bodies", 0))
        # The screened holding area is only set up once a firefighter has
        # confirmed a death - not before the fire, and not if nobody died.
        if not leave and self.holding_started is None and any(
                a.casualty and a.id in self.found for a in sim.agents):
            self.holding_started = t
            self.events.append("Fatality confirmed: setting up a screened holding area for "
                               "the deceased behind the building")
        if (self.holding_started is not None and not self.holding_ready
                and t - self.holding_started >= HOLDING_SETUP_TIME):
            self.holding_ready = True
            self.events.append("Holding area for the deceased ready (screened)")
        if leave:
            for a in sim.agents:
                if a.casualty and a.id in self.found and a.id not in self.left_reported:
                    self.left_reported.add(a.id)
                    room = sim.environment.room_at(a.cell) or "corridor"
                    self.events.append(f"Deceased (occupant {a.id}) located in {room}, floor "
                                       f"{a.cell[0] + 1}: left in place, area marked for "
                                       "the fire investigators")
        if (self.secondary_done and not fire
                and not any(a.needs_rescue for a in sim.agents)
                and all(a.recovered or (leave and a.id in self.found)
                        for a in sim.agents if a.casualty)):
            self.all_clear = True
            self._event("clear", "All clear - building searched, everyone accounted for")
        if self.firefighters and all(ff.done for ff in self.firefighters):
            self._event("done", "Operation complete - crews back at the trucks")
        self._update_status(t)

    def _observe(self, sim):
        """Firefighters inside clear search points and find people."""
        env = sim.environment
        for ff in self.firefighters:
            if not ff.inside or not ff.on_level_cell():
                continue
            f, x, y = ff.cell
            room = env.room_at(ff.cell)
            for p in self.search_points:
                if p[0] != f or p in self.searched:
                    continue
                d = math.hypot(p[1] - x, p[2] - y)
                same_room = room is not None and self.point_room.get(p) == room
                if d <= SEARCH_RADIUS or (same_room and d <= 7):
                    self.searched.add(p)
                    self.search_claims.pop(p, None)
            for a in sim.agents:
                if a.evacuated or a.carried_by is not None or a.id in self.found:
                    continue
                if a.cell[0] != f:
                    continue
                d = abs(a.cell[1] - x) + abs(a.cell[2] - y)
                if d <= SEE_RANGE or (room is not None and d <= ROOM_SIGHT
                                      and env.room_at(a.cell) == room):
                    self.found.add(a.id)

    def _update_status(self, t):
        fire = getattr(self.sim.hazard, "fire", ())
        searched = f"{len(self.searched)}/{len(self.search_points)} areas searched"
        if t < self.alarm_time:
            self.status = ("No call for help yet" if self.quake
                           else "Alarm not yet raised")
        elif t < self.arrival_time:
            self.status = f"{self.unit} dispatched - arriving in {self.arrival_time - t:4.0f} s"
        elif self.mode is None:
            self.status = "Rescue trucks arriving - size-up" if self.quake \
                else "Fire trucks arriving - size-up"
        elif self.firefighters and all(ff.done for ff in self.firefighters):
            if int(self.sim.settings.get("leave_bodies", 0)):
                left = sum(1 for a in self.sim.agents if a.casualty and not a.recovered)
                self.status = (f"Operation complete - {self.rescued} rescued, "
                               f"{left} deceased left in place for investigators")
            else:
                self.status = (f"Operation complete - {self.rescued} rescued, "
                               f"{self.recovered} bodies recovered")
        elif self.all_clear:
            self.status = "ALL CLEAR - crew returning to trucks"
        elif fire:
            self.status = (f"{self.MODE_TEXT[self.mode]} - {len(fire)} cells burning, "
                           f"{self.rescued} rescued")
        elif not self.secondary_done:
            if self.quake and not getattr(self.sim.hazard, "ignited", False):
                self.status = f"SEARCH & RESCUE: {searched}, {self.rescued} rescued"
            else:
                self.status = f"Fire out - PRIMARY SEARCH: {searched}, {self.rescued} rescued"
        else:
            self.status = (f"Recovering casualties ({self.recovered} recovered)" if self.quake
                           else f"Fire out - recovering casualties ({self.recovered} recovered)")

    @property
    def on_scene(self):
        return sum(ff.inside for ff in self.firefighters)

    @property
    def extinguished(self):
        return sum(ff.extinguished for ff in self.firefighters)