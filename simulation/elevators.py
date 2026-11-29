"""
Passenger lifts and what they do in a fire.

Modelling assumptions (for the report; cf. ASME A17.1 "firefighters'
emergency operation", Phase I recall, and elevator shunt-trip practice):

* NORMAL SERVICE (before the alarm): two lift cars run between the floors.
  They answer calls from people waiting at the lift lobby, take them down
  to the ground floor and let them out there. When no one calls, the cars
  move now and then between floors (other building users).
* FIRE RECALL (Phase I) when the fire alarm sounds, or when the smoke
  detector in a lift lobby senses smoke: the cars ignore all calls, close
  their doors, travel non-stop to the recall floor - the ground floor, or
  the 2nd floor if the ground-floor lift lobby is smoky - and open their
  doors so anyone inside gets out. They then stay parked with the doors
  open, out of passenger service. People still waiting upstairs wait in
  vain, give up and take the stairs (see simulation/agents.py).
* POWER CUT (shunt trip): if fire reaches the lift shaft (a cell next to
  the lift doors or lobby), the lift power is cut at once and a moving car
  stops where it is with its doors shut. Anyone inside is stuck until the
  firefighters reach the car and free them (LIFT_RELEASE_TIME after the
  brigade arrives, the car is hand-wound to the nearest floor).
* POWER FAILURE (night-time power failure setting): same as a power cut,
  for every car; there is no emergency generator for the lifts.
* FIREFIGHTER SERVICE (Phase II, setting ff_lift): once the cars are
  recalled to the ground floor, firefighters may take car 1 (the
  firefighting lift) with their key to reach an upper floor faster -
  only while the ground-floor lift lobby is clear of smoke and there is
  no fire near the shaft on any floor. Following fire-service practice
  they never ride to a floor on fire: they get out on the floor below and
  climb the last flight. With nobody aboard the car goes back to the ground
  floor and waits there with its doors open for the next crew (a crew
  member sends it back). If the power is cut while they ride, they force
  the doors and climb out at the nearest floor after FF_ESCAPE_TIME s.
* SEISMIC OPERATION (earthquake): the seismic switch trips as soon as
  strong shaking is felt. A moving car stops at the next floor in its
  direction of travel, opens its doors and lets everyone out; every car then
  stays out of service with its doors open until inspected (ASME A17.1
  seismic operation, simplified). If the power fails before a moving car
  reaches the floor, it stops between floors with its passengers inside.
* Speed: about one floor per LIFT_FLOOR_TIME seconds; doors take
  DOOR_TIME to open or close. Capacity LIFT_CAPACITY people.

The lifts have their own random number generator for the idle movements,
so they never change the random numbers used by the rest of the model.
"""
import math
import random

LIFT_FLOOR_TIME = 4.0          # s per floor (3.5 m at ~1 m/s, compressed)
DOOR_TIME = 1.5                # s to open or close the doors
DWELL_TIME = 3.0               # s doors stay open at a stop
LIFT_CAPACITY = 8
SMOKE_DETECTOR_LEVEL = 0.10    # lobby smoke detector -> recall
SHUNT_TRIP_DISTANCE = 1        # fire this close to the shaft cuts the power
LIFT_RELEASE_TIME = 40.0       # s after the brigade arrives to free a stuck car
IDLE_TRIP = (6.0, 18.0)        # s between idle trips in normal service
FF_LOBBY_SMOKE_LIMIT = 0.30    # firefighters do not use the lift above this
FF_SHAFT_FIRE_DISTANCE = 4     # ... or with fire this close to the shaft
FF_BOARD_WAIT = 3.0            # s the car waits for more crew before leaving
FF_ESCAPE_TIME = 10.0          # s for a crew to get out of a stopped car


class LiftCar:
    def __init__(self, cid, x, floor):
        self.id = cid
        self.x = x                    # shaft column (grid x)
        self.pos = float(floor)       # current height in floors
        self.target = None            # floor it is travelling to
        self.door = 0.0               # 0 closed .. 1 open
        self.door_goal = 0.0
        self.dwell = 0.0
        self.passengers = []
        self.idle_timer = 0.0
        self.stuck = False            # stopped by a power cut
        self.crew = []                # firefighters aboard (Phase II)
        self.crew_timer = 0.0

    @property
    def floor(self):
        """Floor index if the car is level with a floor, else None."""
        r = round(self.pos)
        return r if abs(self.pos - r) < 1e-3 else None


class ElevatorSystem:
    def __init__(self, sim, seed):
        self.sim = sim
        env = sim.environment
        self.lifts = {e["floor"]: e for e in getattr(env, "elevators", [])}
        self.floors = env.floors
        self.rng = random.Random((int(seed) * 104729 + 31) & 0xFFFFFFFF)
        xs = sorted({d[1] for e in self.lifts.values() for d in e["doors"]})
        self.cars = [LiftCar(i + 1, x, self.rng.randrange(self.floors))
                     for i, x in enumerate(xs)]
        for car in self.cars:
            car.idle_timer = self.rng.uniform(*IDLE_TRIP)
        self.mode = "normal"          # normal / recall / recalled / power cut
        self.recall_floor = 0
        self.events = []
        self.power = True
        self.power_cut_time = None
        self.cut_reason = None
        self.ff_trips = 0
        self.ff_unloads = []          # (floor, was it on fire) - for verification
        self.ff_car = self.cars[0] if self.cars else None
        self.seismic = False          # seismic switch tripped (earthquake)

    # ---- state ------------------------------------------------------------
    @property
    def in_service(self):
        """True while the lifts still answer calls (normal service)."""
        return self.mode == "normal" and self.power

    def ff_available(self):
        """Can firefighters use the firefighting lift (Phase II) now?"""
        car = self.ff_car
        if car is None or not self.power or car.stuck or self.seismic:
            return False
        if self.mode not in ("recalled", "firefighter") or self.recall_floor != 0:
            return False
        if self._lobby_smoke(0) >= FF_LOBBY_SMOKE_LIMIT:
            return False
        return not self._fire_near_shaft(FF_SHAFT_FIRE_DISTANCE)

    def ff_lobby(self, floor):
        cells = self.lobby(floor)
        if not cells:
            return None
        car = self.ff_car
        return min(cells, key=lambda c: abs(c[1] - car.x))

    def ff_stop_floor(self, target_floor):
        """Floor where a crew gets out: never a floor on fire."""
        fire_floors = {c[0] for c in getattr(self.sim.hazard, "fire", ())}
        stop = int(target_floor)
        while stop >= 1 and stop in fire_floors:
            stop -= 1
        return stop

    def ff_ready_at_ground(self):
        car = self.ff_car
        return (self.ff_available() and car.floor == 0 and car.door >= 1.0
                and car.target is None and len(car.crew) < LIFT_CAPACITY)

    def ff_board(self, ff, stop):
        car = self.ff_car
        car.crew.append(ff)
        ff.in_lift = car
        ff.lift_stop = stop
        ff.path = []
        car.crew_timer = FF_BOARD_WAIT
        if self.mode != "firefighter":
            self.mode = "firefighter"
            self.events.append("Firefighters took the firefighting lift (Phase II, key switch)")

    def lobby(self, floor):
        lift = self.lifts.get(floor)
        return lift["lobby"] if lift else []

    def _alarm(self):
        sim = self.sim
        return sim.elapsed >= float(sim.settings.get("alarm_delay", 0.0))

    def _lobby_smoke(self, floor):
        hz = self.sim.hazard
        return max((hz.smoke_at(c) for c in self.lobby(floor)), default=0.0)

    def _fire_at_shaft(self):
        return self._fire_near_shaft(SHUNT_TRIP_DISTANCE)

    def _fire_near_shaft(self, distance):
        fire = getattr(self.sim.hazard, "fire", ())
        if not fire:
            return False
        for floor, lift in self.lifts.items():
            for cx, cy in [(c[1], c[2]) for c in lift["doors"] + lift["lobby"]]:
                for f, x, y in fire:
                    if f == floor and abs(x - cx) + abs(y - cy) <= distance:
                        return True
        return False

    # ---- update -------------------------------------------------------------
    def update(self, dt):
        if self.mode == "normal":
            detector = any(self._lobby_smoke(f) >= SMOKE_DETECTOR_LEVEL for f in self.lifts)
            if self._alarm() or detector:
                self._start_recall("fire alarm" if self._alarm() else "lobby smoke detector")
        if self.power and getattr(self.sim.hazard, "fire", None) and self._fire_at_shaft():
            self._power_cut()

        for car in self.cars:
            if car is self.ff_car and self.mode == "firefighter":
                self._update_ff_car(car, dt)
            else:
                self._update_car(car, dt)

        if not self.power:
            self._free_stuck_passengers()
            self._crew_escape(dt)

    def seismic_stop(self):
        """Earthquake: seismic switch - stop at the next floor, doors open,
        out of service."""
        if self.seismic:
            return
        self.seismic = True
        if self.power:
            self.mode = "seismic"
        moving = 0
        for car in self.cars:
            if car.floor is None or car.target is not None:
                moving += 1
                if car.target is not None and car.target > car.pos:
                    car.seismic_floor = min(self.floors - 1, math.ceil(car.pos - 1e-6))
                else:
                    car.seismic_floor = max(0, math.floor(car.pos + 1e-6))
            else:
                car.seismic_floor = car.floor
            car.target = None
        self.events.append("Seismic switch tripped: lifts stop at the nearest floor, doors open, "
                           "out of service" + (f" ({moving} car(s) were moving)" if moving else ""))

    def power_failure(self):
        """Building power failure: every car stops where it is."""
        if self.power:
            self._power_cut("power failure")

    def _crew_escape(self, dt):
        for car in self.cars:
            if not car.crew:
                continue
            car.crew_timer += dt
            if car.crew_timer >= FF_ESCAPE_TIME:
                floor = int(round(car.pos))
                self._unload_crew(car, floor, everyone=True)
                self.events.append(f"Firefighters forced the doors of the stopped lift and "
                                   f"climbed out (floor {floor + 1})")

    def _unload_crew(self, car, floor, everyone=False):
        if not everyone and any(ff.lift_stop == floor for ff in car.crew):
            fire_floors = {c[0] for c in getattr(self.sim.hazard, "fire", ())}
            self.ff_unloads.append((floor, floor in fire_floors and floor > 0))
        cell = self.ff_lobby(floor)
        keep = []
        for ff in car.crew:
            if everyone or ff.lift_stop == floor:
                ff.leave_lift(cell)
            else:
                keep.append(ff)
        car.crew = keep

    def _update_ff_car(self, car, dt):
        """Firefighting lift under firefighter control (Phase II)."""
        if car.door < car.door_goal:
            car.door = min(car.door_goal, car.door + dt / DOOR_TIME)
        elif car.door > car.door_goal:
            car.door = max(car.door_goal, car.door - dt / DOOR_TIME)
        if not self.power:
            return
        if car.target is not None:                 # travelling
            if car.door > 0.0:
                car.door_goal = 0.0
                return
            if self._move(car, car.target, dt):
                car.target = None
                car.door_goal = 1.0
            return
        if car.door < 1.0:
            car.door_goal = 1.0
            return
        floor = car.floor
        if car.crew:
            self._unload_crew(car, floor)
        if car.crew:
            if floor == 0:
                car.crew_timer -= dt
                if car.crew_timer > 0:
                    return                          # wait a moment for the rest of the crew
                self.ff_trips += 1
            for ff in car.crew:                     # fire may have spread meanwhile
                ff.lift_stop = max(1, self.ff_stop_floor(ff.lift_stop)) \
                    if self.ff_stop_floor(ff.lift_stop) >= 1 else 0
            stops = sorted({ff.lift_stop for ff in car.crew}, key=lambda f: abs(f - car.pos))
            car.target = stops[0]
            return
        if floor != 0:
            car.target = 0                          # sent back for the next crew

    def _start_recall(self, reason):
        self.mode = "recall"
        alternate = self._lobby_smoke(0) >= SMOKE_DETECTOR_LEVEL and self.floors > 1
        self.recall_floor = 1 if alternate else 0
        where = "2nd floor (smoke in the ground-floor lift lobby)" if alternate else "ground floor"
        self.events.append(f"Lifts in fire recall ({reason}): returning non-stop to the {where}")
        # A car already travelling elsewhere reverses at once (no stops).
        for car in self.cars:
            if car.target is not None and car.target != self.recall_floor:
                car.target = self.recall_floor

    def _power_cut(self, reason="shunt trip"):
        self.power = False
        self.mode = "power cut"
        self.cut_reason = reason
        self.power_cut_time = self.sim.elapsed
        between = " - a car stopped between floors" if any(c.floor is None for c in self.cars) else ""
        if reason == "power failure":
            self.events.append("Lifts stopped by the power failure" + between)
        else:
            self.events.append("Fire reached the lift shaft: lift power cut (shunt trip)" + between)
        for car in self.cars:
            car.target = None
            car.crew_timer = 0.0
            if car.floor is not None and car.door > 0.5:
                if car.crew:
                    self._unload_crew(car, car.floor, everyone=True)
                car.door_goal = car.door          # doors stay as they are
                if car.passengers:               # open at a landing: people just walk out
                    self._unload(car, car.floor)
                continue
            car.door_goal = car.door
            car.stuck = bool(car.passengers or car.crew) or car.floor is None

    def _free_stuck_passengers(self):
        brigade = getattr(self.sim, "brigade", None)
        if brigade is None or not brigade.firefighters:
            return
        if self.sim.elapsed < brigade.arrival_time + LIFT_RELEASE_TIME:
            return
        for car in self.cars:
            if car.passengers:
                floor = int(round(car.pos))
                car.pos = float(floor)
                car.door = car.door_goal = 1.0
                n = len(car.passengers)
                self._unload(car, floor)
                car.stuck = False
                self.events.append(f"Firefighters freed {n} people from a stuck lift "
                                   f"(floor {floor + 1})")

    def _hall_calls(self):
        calls = set()
        for a in self.sim.agents:
            if a.elevator_phase == "waiting" and not a.evacuated and a.in_lift is None:
                calls.add(a.cell[0])
        return calls

    def _update_car(self, car, dt):
        # Doors.
        if car.door < car.door_goal:
            car.door = min(car.door_goal, car.door + dt / DOOR_TIME)
        elif car.door > car.door_goal:
            car.door = max(car.door_goal, car.door - dt / DOOR_TIME)
        if not self.power:
            return

        if self.mode == "seismic":
            goal = getattr(car, "seismic_floor", car.floor if car.floor is not None else 0)
            if car.floor == goal:
                car.target = None
                car.door_goal = 1.0
                if car.door >= 1.0 and car.passengers:
                    self._unload(car, goal)
                return
            car.door_goal = 0.0
            if car.door > 0.0:
                return
            self._move(car, goal, dt)
            return

        if self.mode in ("recall", "recalled", "firefighter"):
            goal = self.recall_floor
            if car.floor == goal:
                car.target = None
                car.door_goal = 1.0              # parked with doors open
                if car.door >= 1.0 and car.passengers:
                    self._unload(car, goal)
                if self.mode == "recall" and all(c.floor == goal and c.door >= 1.0 for c in self.cars):
                    self.mode = "recalled"
                    floor = "ground floor" if goal == 0 else "2nd floor"
                    self.events.append(f"Lifts parked on the {floor}, doors open: out of service")
                return
            # Close the doors first (people inside stay in), then go non-stop.
            car.door_goal = 0.0
            if car.door > 0.0:
                return
            self._move(car, goal, dt)
            return

        # ---- normal service ----
        if car.floor is not None and car.door > 0.0:
            if car.door >= 1.0:
                if car.floor == 0 and car.passengers:
                    self._unload(car, 0)
                self._board(car)
                car.dwell -= dt
                if car.dwell <= 0:
                    car.door_goal = 0.0
            return
        if car.target is None:
            if car.passengers:
                car.target = 0
            else:
                calls = self._hall_calls()
                served = {c.target for c in self.cars if c is not car}
                calls -= served
                if calls:
                    car.target = min(calls, key=lambda f: abs(f - car.pos))
                else:
                    car.idle_timer -= dt
                    if car.idle_timer <= 0:
                        car.idle_timer = self.rng.uniform(*IDLE_TRIP)
                        car.target = self.rng.randrange(self.floors)
            if car.target is not None and car.floor == car.target:
                self._open(car)
                car.target = None
                return
        if car.target is not None:
            if self._move(car, car.target, dt):
                car.target = None
                self._open(car)

    def _open(self, car):
        car.door_goal = 1.0
        car.dwell = DWELL_TIME

    def _move(self, car, goal, dt):
        step = dt / LIFT_FLOOR_TIME
        if abs(goal - car.pos) <= step:
            car.pos = float(goal)
            return True
        car.pos += step if goal > car.pos else -step
        return False

    def _board(self, car):
        floor = car.floor
        if floor is None or floor == 0 or not self.in_service:
            return
        for a in self.sim.agents:
            if len(car.passengers) >= LIFT_CAPACITY:
                break
            if (a.elevator_phase == "waiting" and a.in_lift is None and not a.evacuated
                    and a.cell[0] == floor and a.escorted_by is None and a.carried_by is None):
                a.board_lift(car)
                car.passengers.append(a)
                car.dwell = max(car.dwell, 1.0)

    def _unload(self, car, floor):
        cells = self.lobby(floor) or [None]
        for i, a in enumerate(list(car.passengers)):
            a.leave_lift(cells[i % len(cells)])
        car.passengers = []

    def pop_events(self):
        out, self.events = self.events, []
        return out

    # ---- for the 3D view -----------------------------------------------------
    def snapshot(self):
        return [{"x": c.x, "pos": round(c.pos, 3), "door": round(c.door, 2),
                 "n": len(c.passengers), "ff": len(c.crew), "stuck": c.stuck,
                 "fire": c is self.ff_car} for c in self.cars]

    def status(self):
        return {"seismic": "seismic stop - out of service",
                "normal": "in service", "recall": "fire recall - returning to "
                + ("ground floor" if self.recall_floor == 0 else "2nd floor"),
                "recalled": "recalled, out of service",
                "firefighter": "firefighter service (Phase II)",
                "power cut": ("power failure - stopped" if self.cut_reason == "power failure"
                              else "power cut (fire in shaft)")}[self.mode]