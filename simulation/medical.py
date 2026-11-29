"""
Emergency medical services (EMS): ambulances, paramedics, triage,
treatment and transport to hospital.

Modelling assumptions (for the report):
* At a building fire the fire brigade is first on scene. Ambulances are
  dispatched with the alarm and arrive a short delay AFTER the first fire
  truck (median `ems_delay` seconds, varying from run to run with the
  same variability setting as the fire brigade). Without a fire brigade
  the ambulance uses the brigade's response time as its own travel time.
  Further ambulances follow 10-40 s apart.
* Each ambulance carries two paramedics. They work only OUTSIDE the
  building, in the triage area; firefighters bring people out.
* Every injured evacuee and every rescued person is a patient and walks
  (or is carried) to the triage area. On arrival they get a triage tag,
  following the usual mass-casualty colour scheme:
      RED     critical  - rescued after collapsing (incapacitated), or a
                          dose at or above their incapacitation threshold
      YELLOW  serious   - heavy smoke exposure (dose >= 60 % of threshold),
                          a fall, or rescued by firefighters
      GREEN   minor     - everyone else who is injured
* Paramedics treat the most urgent patient first (RED, then YELLOW, then
  GREEN; longest waiting first). Treatment takes a fixed time per tag.
* After treatment, GREEN patients are discharged to the assembly point.
  RED and YELLOW patients are carried on a stretcher to an ambulance and
  taken to hospital. An ambulance takes up to two patients, leaves when
  it is full or nobody else is ready, and returns after a round trip.
* Patients are assumed stable once outside in fresh air: no further dose
  and no deaths outside the building (a simplification).
* Paramedics are never idle on scene. In order of priority they:
    1. take treated RED/YELLOW patients to the ambulance (stretcher);
    2. collect people the firefighters carried out who cannot walk: the
       firefighters lay them just outside the exit and a paramedic brings
       them to triage on a stretcher;
    3. treat waiting patients (most urgent first);
    4. stand by at the entrance while firefighters are bringing someone
       out (one paramedic);
    5. walk round the assembly points and check the evacuees there
       (a short assessment of each person; it does not change the model);
    6. otherwise wait in the triage area.
  On arrival the crew first walks to the triage area and sets it up.
  Outside the building everyone walks around the building footprint.
"""
import math

from simulation.responders import (Vehicle, _route_length, ROAD_START_X, ROAD_Y,
                                   AVENUE_START_Y, TRUCK_SPEED, outside_route)

PARAMEDIC_SPEED = 2.6            # cells/s (1.3 m/s, brisk walk)
STRETCHER_SPEED = 1.5            # cells/s with a stretcher
TREATMENT_TIME = {"RED": 50.0, "YELLOW": 35.0, "GREEN": 20.0}
TAG_ORDER = {"RED": 0, "YELLOW": 1, "GREEN": 2}
AMBULANCE_CAPACITY = 2
HOSPITAL_ROUND_TRIP = 150.0      # s away from the scene per transport
SECOND_AMBULANCE_DELAY = (10.0, 40.0)
PARAMEDICS_PER_AMBULANCE = 2
SETUP_TIME = 8.0                 # s to lay out kit / tarps in the triage area
CHECK_TIME = 5.0                 # s per evacuee assessed at the assembly point

AMBULANCE_SPOTS = [(-14.0, 20.0), (-19.0, 23.0), (-9.0, 23.0)]
TRIAGE_CENTRE = (-13.0, 15.0)
ASSEMBLY_WEST = (-13.0, 4.0)


def triage_tag(agent):
    """Triage colour from the occupant's recorded condition."""
    threshold = agent.susceptibility
    # Earthquake injuries (falling objects): serious -> RED; anyone who was
    # trapped under debris -> at least YELLOW (crush injuries).
    if getattr(agent, "trauma", 0) >= 2:
        return "RED"
    if getattr(agent, "was_pinned", False):
        return "YELLOW"
    if agent.rescued and (agent.incapacitated or agent.dose >= threshold):
        return "RED"
    if agent.dose >= threshold:
        return "RED"
    if agent.fell or agent.rescued or agent.dose >= 0.6 * threshold:
        return "YELLOW"
    return "GREEN"


def _step_towards(pos, goal, step):
    dx, dy = goal[0] - pos[0], goal[1] - pos[1]
    d = math.hypot(dx, dy)
    if d <= step or d < 1e-9:
        return [goal[0], goal[1]], True
    return [pos[0] + dx / d * step, pos[1] + dy / d * step], False


class Ambulance:
    def __init__(self, amb_id, spot, arrival_time):
        self.id = amb_id
        self.spot = spot
        self.loaded = []                 # patients on board
        self.reserved = 0                # stretchers on their way
        self.trips = 0
        self.state = "dispatched"
        self.vehicle = Vehicle("ambulance", self._arrival_route(), arrival_time)
        self.return_time = None

    def _arrival_route(self):
        sx, sy = self.spot
        return [(ROAD_START_X, AVENUE_START_Y), (ROAD_START_X, ROAD_Y + 1.5),
                (sx, ROAD_Y + 1.5), (sx, sy)]

    @property
    def pos(self):
        return self.vehicle.pos

    @property
    def on_scene(self):
        return self.state == "on scene"

    @property
    def free_space(self):
        return AMBULANCE_CAPACITY - len(self.loaded) - self.reserved

    def depart(self, t):
        route = list(reversed(self._arrival_route()))
        length = _route_length(route)
        self.vehicle = Vehicle("ambulance", route, t + length / TRUCK_SPEED)
        self.vehicle.start_time = t
        self.state = "to hospital"
        self.return_time = t + HOSPITAL_ROUND_TRIP

    def update(self, t):
        self.vehicle.update(t)
        if self.state == "dispatched" and self.vehicle.arrived:
            self.state = "on scene"
        elif self.state == "to hospital" and self.vehicle.arrived:
            self.vehicle.visible = False
            if t >= self.return_time:
                self.loaded = []
                self.trips += 1
                self.vehicle = Vehicle("ambulance", self._arrival_route(),
                                       t + _route_length(self._arrival_route()) / TRUCK_SPEED)
                self.state = "returning"
        elif self.state == "returning" and self.vehicle.arrived:
            self.state = "on scene"


class Paramedic:
    def __init__(self, pm_id, ambulance):
        self.id = pm_id
        self.ambulance = ambulance
        self.pos = list(ambulance.pos)
        self.state = "Setting up"
        self.patient = None
        self.timer = SETUP_TIME
        self.target_ambulance = None
        self.on_board = False
        self.setup_done = False
        self.activity = None             # ("check", agent) / ("entrance", pos)
        self.route = []
        self.goal = None
        self.checked = 0

    def walk(self, env, goal, speed, dt):
        """Walk towards goal around the building footprint. True on arrival."""
        goal = (float(goal[0]), float(goal[1]))
        if self.goal != goal:
            self.route = outside_route(env, tuple(self.pos), goal)[1:] or [goal]
            self.goal = goal
        step = speed * dt
        while self.route and step > 1e-9:
            target = self.route[0]
            d = math.hypot(target[0] - self.pos[0], target[1] - self.pos[1])
            if d <= step:
                self.pos = [float(target[0]), float(target[1])]
                step -= d
                self.route.pop(0)
            else:
                self.pos = [self.pos[0] + (target[0] - self.pos[0]) / d * step,
                            self.pos[1] + (target[1] - self.pos[1]) / d * step]
                step = 0.0
        return not self.route

    @property
    def free(self):
        return self.patient is None and not self.on_board


class EMSService:
    def __init__(self, sim, ambulances, delay, variability, brigade=None):
        self.sim = sim
        rng = sim.rng
        self.alarm_time = float(sim.settings["alarm_delay"])
        factor = math.exp(rng.gauss(0.0, float(variability))) if variability > 0 else 1.0
        if brigade is not None:
            # Follows the first fire truck.
            base = brigade.arrival_time
        else:
            base = self.alarm_time + float(sim.settings["response_time"]) * factor
        self.arrival_time = base + float(delay) * factor
        self._delay = float(delay) * factor
        self._factor = factor
        # Earthquake: only sent when someone reports injured people.
        self.dispatched = getattr(sim, "scenario", "Fire") != "Earthquake"
        if not self.dispatched:
            self.alarm_time = math.inf
            self.arrival_time = math.inf
        self.ambulances = []
        arrival = self.arrival_time
        for i in range(int(ambulances)):
            spot = AMBULANCE_SPOTS[i % len(AMBULANCE_SPOTS)]
            self.ambulances.append(Ambulance(i + 1, spot, arrival))
            arrival += rng.uniform(*SECOND_AMBULANCE_DELAY)
        self.paramedics = []
        self.events = []
        self._spawned = set()
        self._slot = 0

    # -----------------------------------------------------------------
    @property
    def vehicles(self):
        return [a.vehicle for a in self.ambulances if a.vehicle.visible]

    def pop_events(self):
        events, self.events = self.events, []
        return events

    def triage_spot(self):
        """Next place in the triage area (spread out in rows)."""
        n = self._slot
        self._slot += 1
        cx, cy = TRIAGE_CENTRE
        return (cx - 3.5 + (n % 5) * 1.75, cy - 2.0 + (n // 5 % 3) * 1.9)

    def patients(self):
        return [a for a in self.sim.agents if getattr(a, "patient", False)]

    # -----------------------------------------------------------------
    def update(self, dt):
        t = self.sim.elapsed
        for amb in self.ambulances:
            amb.update(t)
            if amb.on_scene and amb.id not in self._spawned:
                self._spawned.add(amb.id)
                self.events.append(f"Ambulance {amb.id} on scene - paramedics to triage")
                returning_crew = [pm for pm in self.paramedics if pm.ambulance is amb]
                for k in range(PARAMEDICS_PER_AMBULANCE):
                    if returning_crew:
                        break
                    pm = Paramedic(len(self.paramedics) + 1, amb)
                    pm.pos = [amb.pos[0] + (k - 0.5) * 1.2, amb.pos[1] - 1.5]
                    self.paramedics.append(pm)
            if amb.state in ("returning", "on scene"):
                for pm in self.paramedics:
                    if pm.ambulance is amb and pm.on_board and amb.on_scene:
                        pm.on_board = False
                        pm.pos = [amb.pos[0], amb.pos[1] - 1.5]

        # Patients reaching the triage area are tagged and wait.
        for a in self.patients():
            if a.treatment_state is None and a.outside_pos is not None and \
                    math.hypot(a.outside_goal[0] - a.outside_pos[0],
                               a.outside_goal[1] - a.outside_pos[1]) < 0.3:
                a.triage = triage_tag(a)
                a.treatment_state = "waiting"
                a.wait_start = t

        hz = self.sim.hazard
        shaking = hasattr(hz, "ground_level") and hz.ground_level()[0] >= 0.05
        for pm in self.paramedics:
            pm.covering = shaking and not pm.on_board
            if pm.covering:
                continue                  # aftershock: crouch until it passes
            self._update_paramedic(pm, dt, t)

        self._assign(t)
        self._dispatch_full_ambulances(t)

    def _assign(self, t):
        # Each crew works for its own ambulance; a crew whose ambulance is
        # already full (or about to be) takes no new patients: they leave.
        free = [pm for pm in self.paramedics
                if pm.free and pm.setup_done and pm.ambulance.on_scene
                and pm.ambulance.free_space > 0]
        if not free:
            return
        # 1) Stabilise and transport: treated RED/YELLOW patients go to the
        #    ambulance before anyone new is started on.
        ready = sorted(
            [a for a in self.patients() if a.treatment_state == "awaiting transport"],
            key=lambda a: (TAG_ORDER[a.triage], a.wait_start))
        for patient in ready:
            crews = [p for p in free if p.ambulance.free_space > 0]
            if not crews:
                break
            pm = min(crews, key=lambda p: math.hypot(p.pos[0] - patient.outside_pos[0],
                                                     p.pos[1] - patient.outside_pos[1]))
            free.remove(pm)
            pm.activity = None
            amb = pm.ambulance              # crews load their own ambulance
            amb.reserved += 1
            pm.patient = patient
            pm.target_ambulance = amb
            pm.state = "To stretcher"
            patient.treatment_state = "stretcher"
        # 2) Collect people carried out who cannot walk (stretcher).
        at_exit = [a for a in self.patients() if a.treatment_state == "at exit"]
        for patient in sorted(at_exit, key=lambda a: a.wait_start or 0.0):
            if not free:
                return
            pm = min(free, key=lambda p: math.hypot(p.pos[0] - patient.outside_pos[0],
                                                    p.pos[1] - patient.outside_pos[1]))
            free.remove(pm)
            pm.patient = patient
            pm.activity = None
            pm.state = "To pickup"
            patient.treatment_state = "pickup"
        # 3) Treatment, most urgent and longest-waiting first.
        waiting = sorted(
            [a for a in self.patients() if a.treatment_state == "waiting"],
            key=lambda a: (TAG_ORDER[a.triage], a.wait_start))
        for patient in waiting:
            if not free:
                return
            pm = min(free, key=lambda p: math.hypot(p.pos[0] - patient.outside_pos[0],
                                                    p.pos[1] - patient.outside_pos[1]))
            free.remove(pm)
            pm.patient = patient
            pm.activity = None
            pm.state = "To patient"
            patient.treatment_state = "assigned"

    def _post(self, pm):
        """Waiting position of a paramedic in the triage area."""
        cx, cy = TRIAGE_CENTRE
        return (cx - 4.5 + (pm.id % 4) * 1.4, cy + 3.6)

    def _rescue_in_progress(self):
        brigade = getattr(self.sim, "brigade", None)
        if brigade is None:
            return None
        for ff in brigade.firefighters:
            victim = ff.carrying or ff.escorting
            if victim is not None and not victim.casualty:
                return ff
        if brigade.known_living_victims():
            return brigade.firefighters[0] if brigade.firefighters else None
        return None

    def _idle(self, pm, dt, t):
        """What a paramedic does when no patient needs them."""
        env = self.sim.environment
        if not pm.setup_done:
            if pm.walk(env, self._post(pm), PARAMEDIC_SPEED, dt):
                pm.state = "Setting up"
                pm.timer -= dt
                if pm.timer <= 0:
                    pm.setup_done = True
                    pm.state = "Standing by"
            else:
                pm.state = "To triage"
            return

        # Stand by at the entrance while firefighters bring someone out.
        ff = self._rescue_in_progress()
        at_entrance = [o for o in self.paramedics
                       if o is not pm and o.activity and o.activity[0] == "entrance"]
        if ff is not None and (pm.activity and pm.activity[0] == "entrance"
                               or not at_entrance):
            ref = ff.cell if ff.inside else (0, 0, 0)
            exits = self.sim.environment.exits
            ex = min(exits, key=lambda e: abs(e[1] - ref[1]) + abs(e[2] - ref[2]))
            spot = (ex[1] + (-2.5 if ex[1] == 0 else 2.5), ex[2] + 1.5)
            pm.activity = ("entrance", spot)
            if pm.walk(env, spot, PARAMEDIC_SPEED, dt):
                pm.state = "At entrance"
            else:
                pm.state = "To entrance"
            return
        if pm.activity and pm.activity[0] == "entrance":
            pm.activity = None

        # Check the evacuees at the assembly points.
        if pm.activity and pm.activity[0] == "check":
            a = pm.activity[1]
            spot = (a.outside_pos[0] + 0.9, a.outside_pos[1])
            if pm.walk(env, spot, PARAMEDIC_SPEED, dt):
                pm.state = "Checking"
                pm.timer -= dt
                if pm.timer <= 0:
                    a.checked = True
                    pm.checked += 1
                    pm.activity = None
            else:
                pm.state = "To evacuee"
            return
        claimed = {id(o.activity[1]) for o in self.paramedics
                   if o.activity and o.activity[0] == "check"}
        candidates = [a for a in self.sim.agents
                      if a.evacuated and not a.patient and not getattr(a, "checked", False)
                      and a.outside_pos is not None and a.outside_goal is not None
                      and id(a) not in claimed
                      and math.hypot(a.outside_goal[0] - a.outside_pos[0],
                                     a.outside_goal[1] - a.outside_pos[1]) < 0.3]
        if candidates:
            a = min(candidates, key=lambda c: math.hypot(c.outside_pos[0] - pm.pos[0],
                                                         c.outside_pos[1] - pm.pos[1]))
            pm.activity = ("check", a)
            pm.timer = CHECK_TIME
            pm.state = "To evacuee"
            return
        pm.state = "Standing by" if pm.walk(env, self._post(pm), PARAMEDIC_SPEED, dt) \
            else "To triage"

    def _update_paramedic(self, pm, dt, t):
        if pm.on_board:
            return
        p = pm.patient
        if p is None:
            if pm.ambulance.on_scene or pm.setup_done:
                self._idle(pm, dt, t)
            return

        env = self.sim.environment
        # Stand on the side away from the building.
        side = 0.8 if p.outside_pos[0] > env.width / 2.0 else -0.8
        beside = (p.outside_pos[0] + side, p.outside_pos[1])
        if pm.state == "To pickup":
            if pm.walk(env, beside, PARAMEDIC_SPEED, dt):
                pm.state = "Carrying in"
                p.on_stretcher = True
                p.treatment_state = "carried to triage"
                p.triage_goal = self.triage_spot()
            return
        if pm.state == "Carrying in":
            goal = (p.triage_goal[0] + 0.9, p.triage_goal[1])
            arrived = pm.walk(env, goal, STRETCHER_SPEED, dt)
            p.outside_pos = [pm.pos[0] - 0.9, pm.pos[1]]
            pm.pos = list(pm.pos)
            if arrived:
                p.outside_pos = list(p.triage_goal)
                p.outside_goal = tuple(p.triage_goal)
                p.outside_route = []
                p.on_stretcher = False
                p.triage = triage_tag(p)
                p.wait_start = t
                pm.state = "Treating"          # treat straight away
                pm.timer = TREATMENT_TIME[p.triage]
                p.treatment_state = "treating"
                self.events.append(f"Paramedics brought occupant {p.id} to triage "
                                   f"({p.triage})")
            return
        if pm.state == "To patient":
            arrived = pm.walk(env, beside, PARAMEDIC_SPEED, dt)
            if arrived:
                pm.state = "Treating"
                pm.timer = TREATMENT_TIME[p.triage]
                p.treatment_state = "treating"
        elif pm.state == "Treating":
            pm.timer -= dt
            if pm.timer <= 0:
                p.treated_time = t
                if p.triage == "GREEN":
                    p.treatment_state = "discharged"
                    angle = p.id * 2.39996
                    p.outside_goal = (ASSEMBLY_WEST[0] + 2.5 * math.cos(angle),
                                      ASSEMBLY_WEST[1] + 2.5 * math.sin(angle))
                    p.outside_route = []
                else:
                    p.treatment_state = "awaiting transport"
                    p.wait_start = t
                pm.patient = None
        elif pm.state == "To stretcher":
            arrived = pm.walk(env, beside, PARAMEDIC_SPEED, dt)
            if arrived:
                pm.state = "Stretcher"
                p.on_stretcher = True
        elif pm.state == "Stretcher":
            amb = pm.target_ambulance
            target = (amb.pos[0], amb.pos[1] - 2.0)
            pm.pos, arrived = _step_towards(pm.pos, target, STRETCHER_SPEED * dt)
            p.outside_pos = [pm.pos[0] - 0.9, pm.pos[1]]
            p.outside_goal = tuple(p.outside_pos)
            if arrived:
                pm.route = []
                amb.reserved -= 1
                amb.loaded.append(p)
                p.on_stretcher = False
                p.treatment_state = "in ambulance"
                pm.patient = None
                pm.target_ambulance = None
                pm.state = "Standing by"

    def _dispatch_full_ambulances(self, t):
        for amb in self.ambulances:
            if not amb.on_scene or not amb.loaded or amb.reserved:
                continue
            others_coming = any(a.treatment_state in ("awaiting transport", "treating",
                                                      "assigned", "waiting")
                                and a.triage in ("RED", "YELLOW")
                                for a in self.patients())
            crew = [pm for pm in self.paramedics if pm.ambulance is amb]
            crew_free = all(pm.free for pm in crew)
            if (len(amb.loaded) >= AMBULANCE_CAPACITY or not others_coming) and crew_free:
                for p in amb.loaded:
                    p.treatment_state = "to hospital"
                    p.hospital = True
                    p.outside_pos = None
                for pm in crew:
                    pm.on_board = True
                amb.depart(t)
                self.events.append(
                    f"Ambulance {amb.id} leaving for hospital with {len(amb.loaded)} patient(s)")

    # -----------------------------------------------------------------
    def crew_on_scene(self):
        return any(pm.setup_done and not pm.on_board for pm in self.paramedics)

    @property
    def checked(self):
        return sum(pm.checked for pm in self.paramedics)

    @property
    def treated(self):
        return sum(1 for a in self.patients() if a.treated_time is not None)

    @property
    def to_hospital(self):
        return sum(1 for a in self.patients() if a.hospital)

    @property
    def waiting(self):
        return sum(1 for a in self.patients()
                   if a.treatment_state in ("waiting", "assigned", "at exit", "pickup"))

    def dispatch(self, t, reason):
        """Earthquake: injured people reported - send the ambulances."""
        if self.dispatched:
            return
        from hazards.earthquake import QUAKE_RESPONSE_FACTOR
        self.dispatched = True
        self.alarm_time = t
        self.arrival_time = t + (float(self.sim.settings["response_time"]) * QUAKE_RESPONSE_FACTOR
                                 * self._factor + self._delay)
        arrival = self.arrival_time
        for amb in self.ambulances:
            amb.vehicle = Vehicle("ambulance", amb._arrival_route(), arrival)
            arrival += self.sim.rng.uniform(*SECOND_AMBULANCE_DELAY)
        self.events.append(f"Ambulances dispatched ({reason}) - arriving in about "
                           f"{self.arrival_time - t:.0f} s")

    @property
    def status(self):
        t = self.sim.elapsed
        if not self.ambulances:
            return "No ambulances"
        if t < self.alarm_time:
            return "No call for an ambulance yet" if not self.dispatched else "EMS not yet called"
        if t < self.arrival_time:
            return f"Ambulance arriving in {self.arrival_time - t:3.0f} s"
        return (f"EMS: {self.treated} treated, {self.to_hospital} to hospital, "
                f"{self.waiting} waiting")