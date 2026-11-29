import math
import random

import numpy as np
import statistics

from simulation.environment import Building
from simulation.agents import Occupant, GROUP_GATHER_TIME
from simulation.responders import FireBrigade, outside_route
from simulation.city import CityLife
from simulation.elevators import ElevatorSystem
from simulation.medical import EMSService

from hazards.fire import FireHazard
from hazards.drill import DrillHazard
from algorithms.pathfinding import astar
from simulation.scenarios import build_settings, resolve_origin

from hazards.earthquake import EarthquakeHazard, REPORT_DELAY, MISSING_AFTER

from config import AGENT_COUNT, DEFAULT_HAZARD_INTENSITY

LUNCH_SHARE = 0.5               # lunchtime: share of the people in the cafeteria
EVENING_SHARE = 0.25            # evening: share of the people still in
EVENING_EXTRA_ABSENCE = 0.4     # evening: wardens more likely to have gone home


SCENARIOS = {
    "Fire": FireHazard,
    "Earthquake": EarthquakeHazard,
    "Drill": DrillHazard,
}

# Ground shaking at which people outside crouch (evacuees, responders).
OUTSIDE_COVER_G = 0.05
# Where a fire after the earthquake can start (gas or electrical sources).
QUAKE_IGNITION_ORIGINS = ("pantry", "cafeteria", "server")
# A person hit by a falling object: probabilities of a minor / serious /
# fatal injury when unprotected (modelling assumption; covering under a
# desk or table removes most of the risk - see Occupant.cover_protection).
# Heavy debris and toppling furniture can also TRAP someone (cannot get out
# alone, needs freeing), even without a serious injury. Taking cover under a
# desk lowers the chance only partly - the desk can be boxed in [A].
STRIKE_TRAP = {"heavy": 0.35, "shelf": 0.30}
TRAP_COVER_EFFECT = 0.6
# A heavy section of ceiling also catches people right next to where it lands,
# with half the chances [A].
HEAVY_SPREAD = 0.5
STRIKE_INJURY = {
    "tiles":   (0.25, 0.00, 0.000),
    "fixture": (0.45, 0.10, 0.000),
    "heavy":   (0.40, 0.30, 0.030),
    "shelf":   (0.40, 0.30, 0.020),
}

# Outside the building (grid units; the building spans x 0..29, y 0..23).
ASSEMBLY_POINTS = {"West": (-13.0, 4.0), "East": (42.0, 4.0)}
TRIAGE_POINT = (-13.0, 15.0)     # injured evacuees go to the ambulance


NOT_MOVING_STATES = {"Waiting", "Sheltering", "Incapacitated", "Casualty", "In lift", "Safe"}

class Simulation:
    def __init__(
        self,
        scenario="Fire",
        agent_count=AGENT_COUNT,
        walking_speed=1.0,
        hazard_intensity=DEFAULT_HAZARD_INTENSITY,
        seed=None,
        settings=None
    ):
        # A complete settings dict (see simulation/scenarios.py) takes
        # priority. The positional arguments are kept so older code
        # such as Simulation("Fire", 45, 1.0, 1.0) still works.
        if settings is None:
            settings = build_settings(
                hazard=scenario,
                agent_count=int(agent_count),
                walking_speed=float(walking_speed),
                hazard_intensity=float(hazard_intensity),
            )
        self.settings = build_settings(**settings)
        self.seed = seed
        # The dashboard keeps the fire and firefighters running after the
        # last occupant is out; experiments stop at that point.
        self.run_after_finish = False

        self.reset()

    # Read-only shortcuts used by the dashboard and older code.
    @property
    def agent_count(self):
        return int(self.settings["agent_count"])

    @property
    def walking_speed(self):
        return float(self.settings["walking_speed"])

    @property
    def hazard_intensity(self):
        return float(self.settings["hazard_intensity"])

    def reset(self, scenario=None, seed=None):
        if scenario is not None:
            self.settings["hazard"] = scenario
        self.scenario = self.settings["hazard"]

        if seed is not None:
            self.seed = seed

        # Private random-number generator for this run. With a seed the
        # run is fully reproducible; without one it is different each time.
        self.rng = random.Random(self.seed)

        s = self.settings
        self.environment = Building(blocked=s["blocked"])

        if self.scenario == "Earthquake":
            # The earthquake's own random numbers come from the hazard; the
            # possible ignition point is picked with a derived generator.
            qseed = random.Random(None if self.seed is None
                                  else (int(self.seed) * 6364136223846793005 + 11) & 0xFFFFFFFF)
            origin = resolve_origin(qseed.choice(QUAKE_IGNITION_ORIGINS))
            self.hazard = EarthquakeHazard(
                self.environment,
                peis=int(s["eq_peis"]),
                duration=float(s["eq_duration"]),
                aftershocks=bool(int(s["eq_aftershocks"])),
                fire_mode=int(s["eq_fire"]),
                ignition_cell=origin,
                rng=self.rng,
                sprinklers=bool(int(s["sprinklers"])),
                spread_multiplier=s["fire_spread"],
                smoke_multiplier=s["smoke_amount"],
                early_warning=bool(int(s.get("eq_warning", 0))),
            )
            # The cue to leave is the end of the shaking (PHIVOLCS drill:
            # drop, cover and hold, then evacuate once it stops).
            s["alarm_delay"] = round(self.hazard.shake_end, 1)
        elif self.scenario == "Fire":
            self.hazard = FireHazard(
                self.environment,
                origin=resolve_origin(s["fire_origin"], self.environment, self.rng),
                spread_multiplier=s["fire_spread"],
                smoke_multiplier=s["smoke_amount"],
                rng=self.rng,
                sprinklers=bool(int(s["sprinklers"])),
            )
        else:
            self.hazard = SCENARIOS[self.scenario](self.environment)
        self.hazard.intensity = self.hazard_intensity

        behaviour = {
            "pre_movement_median": s["pre_movement_median"],
            "alarm_delay": s["alarm_delay"],
            "panic_sensitivity": s["panic_sensitivity"],
        }

        self.agents = []

        cells = self.environment.random_spawn_cells()
        self._walkable_cell_count = max(1, len(cells))
        if self.scenario == "Fire":
            # Nobody starts within 2 cells of the ignition point (the fire
            # is assumed to start at an unattended object).
            of, ox, oy = self.hazard.origin
            cells = [c for c in cells
                     if not (c[0] == of and abs(c[1] - ox) + abs(c[2] - oy) <= 2)]
        self.rng.shuffle(cells)
        # People who start where the fire may cut them off.
        self.trapped_start = []
        chosen = []
        trapped = s.get("trapped_room")
        if trapped:
            # Trapped presets: a given room, with a fixed or random count.
            name, floor, count = trapped[0], int(trapped[1]), trapped[2]
            if isinstance(count, (list, tuple)):
                count = self.rng.randint(int(count[0]), int(count[1]))
            box = self.environment.rooms.get((floor, name))
            if box is None:
                raise ValueError(f"Unknown room {name} on floor {floor + 1}")
            x0, y0, x1, y1 = box
            inside = [c for c in cells if c[0] == floor and x0 <= c[1] <= x1 and y0 <= c[2] <= y1]
            chosen = inside[:int(count)]
        elif self.scenario == "Fire" and int(s.get("trapped_max", 0)) > 0:
            # Any fire: 0..trapped_max people start in rooms whose way out
            # passes close to where the fire starts.
            count = self.rng.randint(0, int(s["trapped_max"]))
            behind = self._rooms_behind_fire()
            # Prefer spots in other rooms (behind a door, out of sight of the
            # fire); the far side of the fire's own room otherwise.
            origin_room = self.environment.room_at(self.hazard.origin)
            other = [c for c in cells if c in behind
                     and self.environment.room_at(c) not in (origin_room, None)]
            same = [c for c in cells if c in behind and c not in other]
            chosen = (other + same)[:count]
        # Time of day: lunchtime fills the cafeteria; in the evening only a
        # quarter of the people are still in.
        tod = int(s.get("time_of_day", 0))
        n_people = self.agent_count
        if tod == 2:
            n_people = max(3, int(round(n_people * EVENING_SHARE)))
        if tod == 1:
            box = self.environment.rooms.get((0, "Cafeteria"))
            if box is not None:
                x0, y0, x1, y1 = box
                cafe = [c for c in cells if c[0] == 0 and x0 <= c[1] <= x1 and y0 <= c[2] <= y1
                        and c not in chosen]
                lunch = cafe[:int(round(LUNCH_SHARE * n_people))]
                cells = lunch + [c for c in cells if c not in lunch]
        if chosen:
            cells = chosen + [c for c in cells if c not in chosen]
            self.trapped_start = list(chosen)

        for i, cell in enumerate(cells[:n_people]):
            impaired = self.rng.random() < float(s["mobility_impaired"])
            lift = self.rng.random() < float(s["elevator_users"])
            self.agents.append(
                Occupant(
                    cell,
                    i + 1,
                    self.walking_speed,
                    behaviour,
                    self.rng,
                    mobility_impaired=impaired,
                    elevator_user=lift,
                )
            )

        # People who start where the fire may cut them off react late (they
        # are the ones who did not notice the alarm at first).
        start_cells = set(self.trapped_start)
        for agent in self.agents:
            if agent.cell in start_cells:
                agent.make_unaware(self.rng)

        # Visitors (own RNG): they only know the main entrance.
        vrng = random.Random(None if self.seed is None else (int(self.seed) * 92821 + 5) & 0xFFFFFFFF)
        share = float(s.get("visitors", 0.0))
        for agent in self.agents:
            if agent.cell not in start_cells and vrng.random() < share:
                agent.make_visitor()

        # Fire wardens: up to N per floor (the first occupants in random spawn
        # order who are staff and not mobility-impaired). Each sweeps the rooms
        # nearest to them. A warden may be away that day.
        self.absent_wardens = []
        per_floor = int(s["fire_wardens"])
        absence = float(s.get("warden_absence", 0.0)) + (EVENING_EXTRA_ABSENCE if tod == 2 else 0.0)
        if per_floor:
            for floor in range(self.environment.floors):
                staff = [a for a in self.agents if a.cell[0] == floor and not a.mobility_impaired
                         and not a.visitor and a.cell not in start_cells]
                wardens = []
                for agent in staff:
                    if len(wardens) >= per_floor:
                        break
                    if any(abs(agent.cell[1] - w.cell[1]) + abs(agent.cell[2] - w.cell[2]) < 6
                           for w in wardens):
                        continue                    # spread them over the floor
                    wardens.append(agent)
                present = []
                for w in wardens:
                    if vrng.random() < absence:
                        self.absent_wardens.append(floor)
                    else:
                        present.append(w)
                for w, route in zip(present, self._split_sweep(floor, present)):
                    w.make_warden(route, self.rng)

        if self.scenario in ("Fire", "Earthquake") and int(s["firefighters"]) > 0:
            self.brigade = FireBrigade(self, s["firefighters"], s["response_time"],
                                       s["response_variability"])
        else:
            self.brigade = None

        if self.scenario in ("Fire", "Earthquake") and int(s["ambulances"]) > 0:
            self.ems = EMSService(self, s["ambulances"], s["ems_delay"],
                                  s["response_variability"], self.brigade)
        else:
            self.ems = None

        self.elapsed = 0.0
        self.running = False

        # Background city life (traffic, pedestrians, bystanders). Own RNG
        # derived from the seed, so it never changes the model results.
        city_seed = self.seed if self.seed is not None else random.randrange(2 ** 31)
        self.city = CityLife(self, city_seed)
        # Lifts: normal service until the alarm, then fire recall.
        self.lifts = ElevatorSystem(self, city_seed)
        self.environment.lift_system = self.lifts
        if hasattr(self.hazard, "prop_doors"):
            self.hazard.prop_doors(float(s.get("doors_propped", 0.0)),
                                   random.Random((int(city_seed) * 31 + 7) & 0xFFFFFFFF))

        # Groups (families, friends, colleagues). Own RNG so that changing the
        # group share does not reshuffle everything else in the run.
        self._form_groups(float(s.get("groups", 0.0)), city_seed)

        # Night-time power failure: building lights out after the fire has
        # damaged the wiring (30-90 s after it starts); emergency lighting only.
        self.environment.power_out = False
        self.environment.ff_on_stairs = []
        self.power_fail_time = None
        if int(s.get("power_failure", 0)) and self.scenario == "Fire":
            prng = random.Random((int(city_seed) * 7919 + 101) & 0xFFFFFFFF)
            self.power_fail_time = prng.uniform(30.0, 90.0)
        if self.scenario == "Earthquake":
            self.power_fail_time = self.hazard.power_cut_time
            # Who drops, covers and holds (own RNG: the share does not
            # reshuffle the rest of the run).
            drng = random.Random((int(city_seed) * 48271 + 3) & 0xFFFFFFFF)
            share = float(s.get("eq_dch", 1.0))
            for agent in self.agents:
                agent.dch = drng.random() < share
                agent.freeze_type = "freeze" if drng.random() < 0.5 else "run"
        self.quake_strikes = []          # (time, occupant id, object, injury)

        # history: (time, safe, remaining, density) - used by the chart
        self.history = []
        # detailed history: one dict per second, for analysis/export
        self.history_detail = []

        self.event_log = [f"{self.scenario} scenario initialized"]
        self._fire_floors_logged = set(getattr(self.hazard, "floors_reached", set()))
        if self.scenario == "Earthquake":
            # A fire after the quake starts on the ignition floor - not a "spread".
            self._fire_floors_logged = {self.hazard.origin[0]}
        if s["blocked"]:
            self.event_log.append("Unavailable: " + ", ".join(s["blocked"]))
        if self.scenario == "Earthquake":
            self.event_log.append(f"Earthquake at {self.hazard.shocks[0][0]:.0f} s; occupants "
                                  f"evacuate when the shaking stops ({s['alarm_delay']:.0f} s)")
        elif s["alarm_delay"] > 0:
            self.event_log.append(f"Alarm delayed by {s['alarm_delay']:.0f} s")

        self._sample_timer = 0.0
        self.finished = False
        self.finish_time = None
        self.peak_density_observed = 0
        self.peak_area_density = 0.0
        self._brigade_logged = set()
        self._recovered_logged = set()

    # -------------------------------------------------
    # UPDATE
    # -------------------------------------------------

    def update(self, dt):
        if not self.running:
            return
        if self.finished and not self.run_after_finish:
            return

        self.elapsed += dt
        self.hazard.update(dt)

        snapshot = list(self.agents)

        # Cell occupancy (occupants still inside) for the crowd-capacity
        # rule. Agents update it as they move.
        occupancy = {}
        for agent in snapshot:
            if not agent.evacuated and not agent.casualty and agent.in_lift is None:
                occupancy[agent.cell] = occupancy.get(agent.cell, 0) + 1

        self.peak_density_observed = max(
            self.peak_density_observed, max(occupancy.values(), default=0)
        )
        self.peak_area_density = max(self.peak_area_density,
                                     self._area_density(occupancy))

        before = {a.id: (a.injured, a.incapacitated, a.casualty, a.evacuated,
                         a.awaiting_rescue, a.fell)
                  for a in snapshot}

        if self.power_fail_time is not None and not self.environment.power_out \
                and self.elapsed >= self.power_fail_time:
            self.environment.power_out = True
            self.event_log.append(f"{self.elapsed:6.1f}s POWER FAILURE: building lights out - "
                                  "battery emergency lighting and exit signs only")
            self.lifts.power_failure()

        # Firefighters climbing the stairs (for the counterflow rule).
        ff_up = []
        if self.brigade is not None:
            flights = getattr(self.environment, "stair_flights", ())
            for ff in self.brigade.firefighters:
                if ff.inside and ff.cell in flights and ff.ascending:
                    ff_up.append(ff.cell)
        self.environment.ff_on_stairs = ff_up

        if hasattr(self.hazard, "pop_quake_events"):
            for text in self.hazard.pop_quake_events():
                self.event_log.append(f"{self.elapsed:6.1f}s {text}")
            if self.hazard.lifts_stopped and not self.lifts.seismic:
                self.lifts.seismic_stop()
            self._apply_strikes(snapshot)
        if hasattr(self.hazard, "pop_flashovers"):
            self.event_log.extend(self.hazard.pop_flashovers())
            self._update_tenability(dt)
        self.lifts.update(dt)
        for text in self.lifts.pop_events():
            self.event_log.append(f"{self.elapsed:6.1f}s {text}")

        for agent in snapshot:
            agent.update(dt, self.environment, self.hazard, snapshot, occupancy)

        if self.scenario == "Earthquake":
            self._quake_reports()
        if self.brigade is not None:
            self.brigade.update(dt)
        if self.ems is not None:
            self.ems.update(dt)
        self.city.update(dt)

        for agent in snapshot:
            if agent.evacuated and not before[agent.id][3] and agent.outside_pos is None:
                self.on_evacuated(agent)

        self._update_outside(dt)
        self._log_transitions(before)
        self._accumulate_maps(dt, before)

        self._sample_timer += dt
        if self._sample_timer >= 1.0:
            self._sample_timer = 0.0
            self.history.append((self.elapsed, self.safe_count,
                                 self.remaining, self.average_density))
            self.history_detail.append(self.metrics())
            if len(self.history) > 900:
                self.history.pop(0)

        if not self.finished and self._is_finished():
            self.finished = True
            self.finish_time = self.elapsed
            self.event_log.append(f"{self.elapsed:6.1f}s Evacuation phase complete")
            if not self.run_after_finish:
                self.running = False

    def update_ambient(self, dt):
        """Keep the city moving after the evacuation phase has ended."""
        if self.finished and not self.running:
            self.city.update(dt)

    def _is_finished(self):
        """
        The evacuation phase ends when nobody inside can still make
        progress on their own, and (if a brigade is coming) nobody alive
        is still waiting to be rescued.
        """
        self_evacuating = sum(
            not a.evacuated and not a.casualty and not a.incapacitated
            and not a.awaiting_rescue
            for a in self.agents
        )
        if self_evacuating:
            return False
        if any(a.needs_rescue for a in self.agents):
            # With a brigade: wait until everyone is rescued or lost.
            # Without one: continue until the fire has burned out, so
            # the fate of people left inside is decided by the model.
            if self.brigade is not None or getattr(self.hazard, "fire", ()):
                return False
        return True

    # -------------------------------------------------
    # OUTSIDE THE BUILDING (visual: walk to assembly point)
    # -------------------------------------------------

    def _rooms_behind_fire(self):
        """Cells (on the fire's floor) that the fire could cut off: with the
        area within BLOCK cells of the ignition point closed, they have no
        way out, or a much longer one. People starting there may be trapped."""
        BLOCK, DETOUR = 3, 12
        env = self.environment
        of, ox, oy = self.hazard.origin

        def distances(blocked):
            dist = {e: 0 for e in env.exits if e not in blocked}
            queue = list(dist)
            i = 0
            while i < len(queue):
                c = queue[i]
                i += 1
                for n in env.neighbors(c):
                    if n in dist or n in blocked:
                        continue
                    dist[n] = dist[c] + 1
                    queue.append(n)
            return dist

        near = {(of, x, y) for x in range(ox - BLOCK, ox + BLOCK + 1)
                for y in range(oy - BLOCK, oy + BLOCK + 1)
                if abs(x - ox) + abs(y - oy) <= BLOCK}
        free = distances(set())
        cut = distances(near)
        out = set()
        for c, d in free.items():
            if c[0] != of or c in near or c in env.stair_flights:
                continue
            room = env.room_at(c)
            if room is not None and "stair" in room.lower():
                continue
            if c not in cut or cut[c] > d + DETOUR:
                out.add(c)
        return out

    # -----------------------------------------------------------------
    # ASET / RSET (available vs required safe escape time) per floor
    # -----------------------------------------------------------------
    # ASET: when the floor's escape routes (its corridors) become untenable
    # by either common criterion (assumed thresholds, cf. BS 7974 / SFPE):
    #   * visibility below 10 m for a light-emitting exit sign: Jin (1978)
    #     V = 8 / Cs, so Cs > 0.8 1/m. Smoke concentration c (0..1) in this
    #     model is mapped to Cs = SMOKE_EXTINCTION * c (assumption), so the
    #     limit is c >= 0.4, over more than TENABILITY_SHARE of the corridors;
    #   * air temperature at head height above 60 C (layer model).
    # RSET: time the last person who started on that floor reached a
    # protected stair, another floor or the outside.
    SMOKE_EXTINCTION = 2.0          # 1/m at concentration 1.0 (assumption)
    VISIBILITY_LIMIT = 10.0         # m
    SIGN_K = 8.0                    # light-emitting exit sign (Jin)
    HEAD_TEMP_LIMIT = 60.0          # C
    TENABILITY_SHARE = 0.20

    def _update_tenability(self, dt):
        if not hasattr(self, "aset"):
            self.aset = {}
            self.aset_reason = {}
            self.left_floor = {}
            self.start_floor = {a.id: a.cell[0] for a in self.agents}
            env = self.environment
            self._safe_cells = set(getattr(env, "staircases", set())) | set(getattr(env, "stair_flights", set()))
            self._tenability_timer = 0.0
        for a in self.agents:
            if a.id in self.left_floor or a.casualty:
                continue
            if a.evacuated or a.cell[0] != self.start_floor[a.id] or a.cell in self._safe_cells:
                self.left_floor[a.id] = self.elapsed
        self._tenability_timer -= dt
        if self._tenability_timer > 0:
            return
        self._tenability_timer = 1.0
        h = self.hazard
        limit_c = self.SIGN_K / (self.VISIBILITY_LIMIT * self.SMOKE_EXTINCTION)
        for f, k in getattr(h, "corridor_zone", {}).items():
            if f in self.aset:
                continue
            cells = h.zone[f] == k
            n = int(cells.sum())
            if n == 0:
                continue
            smoky = int((h.smoke_field[f][cells] >= limit_c).sum())
            temp = 20.0 + (h.layer_temp[k] - 20.0) * 0.5      # head height, standing
            reason = None
            if smoky > self.TENABILITY_SHARE * n:
                reason = "visibility below 10 m"
            elif temp > self.HEAD_TEMP_LIMIT:
                reason = "air above 60 C"
            if reason:
                self.aset[f] = self.elapsed
                self.aset_reason[f] = reason
                self.event_log.append(f"{self.elapsed:6.1f}s Escape routes on floor {f + 1} untenable "
                                      f"({reason}) - ASET")

    def aset_rset(self):
        """Per floor: ASET, RSET, margin, people still on the floor at ASET."""
        if not hasattr(self, "aset"):
            return []
        out = []
        for f in range(self.environment.floors):
            people = [a for a in self.agents if self.start_floor.get(a.id) == f]
            if not people:
                continue
            for a in people:     # got out in the very last step
                if a.id not in self.left_floor and a.evacuated:
                    self.left_floor[a.id] = a.evacuation_time
            left = [self.left_floor[a.id] for a in people if a.id in self.left_floor]
            rset = max(left) if len(left) == len(people) else None
            aset = self.aset.get(f)
            late = 0
            if aset is not None:
                late = sum(1 for a in people if self.left_floor.get(a.id, float("inf")) > aset)
            out.append({"floor": f + 1, "people": len(people),
                        "aset": round(aset, 1) if aset is not None else None,
                        "reason": self.aset_reason.get(f),
                        "rset": round(rset, 1) if rset is not None else None,
                        "margin": (round(aset - rset, 1) if aset is not None and rset is not None
                                   else None),
                        "still_on_floor_at_aset": late})
        return out

    # -----------------------------------------------------------------
    # Heatmaps: where people crowded, where they took their dose, where
    # they died (per grid cell, over the whole run).
    # -----------------------------------------------------------------
    def _accumulate_maps(self, dt, before):
        if not hasattr(self, "map_crowd"):
            self.map_crowd, self.map_dose, self.map_deaths = {}, {}, {}
            self._last_dose = {}
        for a in self.agents:
            if a.evacuated or a.recovered:
                continue
            cell = a.cell
            # Crowding counts people on the move (walking, queuing, in the
            # stairs) - not people still at their desks before they react,
            # sheltering behind a door, riding a lift, or down.
            if not a.casualty and a.state not in NOT_MOVING_STATES:
                self.map_crowd[cell] = self.map_crowd.get(cell, 0.0) + dt
            gained = a.dose - self._last_dose.get(a.id, 0.0)
            if gained > 0:
                self.map_dose[cell] = self.map_dose.get(cell, 0.0) + gained
            self._last_dose[a.id] = a.dose
            if a.casualty and a.id not in self.map_deaths:
                self.map_deaths[a.id] = cell

    def heatmap(self, kind):
        """[floor, x, y, value 0..1] for the cells of one heatmap."""
        if kind == "temp":
            h = self.hazard
            if not hasattr(h, "layer_temp"):
                return [], 0.0
            out, top = [], 0.0
            for k, z in enumerate(h.zones):
                t = float(h.layer_temp[k])
                if t < 30.0:
                    continue
                top = max(top, t)
                for f, x, y in np.argwhere(h.zone == k):
                    out.append([int(f), int(x), int(y), round(min(1.0, (t - 20.0) / 880.0), 3)])
            return out, top
        if kind == "deaths":
            data = {}
            for cell in getattr(self, "map_deaths", {}).values():
                data[cell] = data.get(cell, 0) + 1
        else:
            data = getattr(self, "map_crowd" if kind == "crowd" else "map_dose", {})
        if not data:
            return [], 0.0
        values = [v for v in data.values() if v > 0]
        if kind == "deaths" or len(values) < 20:
            top = max(values)
        else:
            # Scale to the 95th percentile: one spot where a person stood still
            # for a long time would otherwise turn every corridor dark blue.
            # The few cells above it show as the top colour ("or more").
            top = float(np.percentile(values, 95))
        return [[c[0], c[1], c[2], round(min(1.0, v / top), 3)] for c, v in data.items() if v > 0], top

    def _form_groups(self, share, seed):
        """Put about `share` of the occupants into groups of 2-4 people who
        start in the same room (wardens, people who start behind the fire,
        wheelchair users and lift users are left out)."""
        self.groups = []
        if share <= 0:
            return
        grng = random.Random((int(seed) * 65537 + 17) & 0xFFFFFFFF)
        env = self.environment
        start = set(getattr(self, "trapped_start", ()))
        free = [a for a in self.agents if not a.warden and a.cell not in start
                and not a.mobility_impaired and not a.elevator_user]
        grng.shuffle(free)
        target = int(round(share * len(self.agents)))
        used = set()
        for a in free:
            if len(used) >= target:
                break
            if a.id in used:
                continue
            room = env.room_at(a.cell)
            mates = [b for b in free if b is not a and b.id not in used
                     and b.cell[0] == a.cell[0] and env.room_at(b.cell) == room
                     and abs(b.cell[1] - a.cell[1]) + abs(b.cell[2] - a.cell[2]) <= 12]
            if not mates:
                continue
            size = min(grng.randint(2, 4), len(mates) + 1, max(2, target - len(used)))
            mates.sort(key=lambda b: abs(b.cell[1] - a.cell[1]) + abs(b.cell[2] - a.cell[2]))
            members = [a] + mates[:size - 1]
            gid = len(self.groups) + 1
            # They gather before leaving: the group starts when its slowest
            # member is ready, plus a short gathering time.
            delay = max(m.reaction_delay for m in members) + grng.uniform(*GROUP_GATHER_TIME)
            for m in members:
                m.group = members
                m.group_id = gid
                m.reaction_delay = delay
                used.add(m.id)
            self.groups.append(members)

    def _split_sweep(self, floor, wardens):
        """Share the floor's rooms between its wardens (nearest warden)."""
        if not wardens:
            return []
        full = self._sweep_route(floor, wardens[0].cell)
        parts = [[] for _ in wardens]
        for target in full:
            k = min(range(len(wardens)), key=lambda i: abs(wardens[i].cell[1] - target[1])
                    + abs(wardens[i].cell[2] - target[2]))
            parts[k].append(target)
        routes = []
        for w, part in zip(wardens, parts):
            route, here = [], w.cell
            while part:
                nxt = min(part, key=lambda c: abs(c[1] - here[1]) + abs(c[2] - here[2]))
                part.remove(nxt)
                route.append(nxt)
                here = nxt
            routes.append(route)
        return routes

    def _sweep_route(self, floor, start):
        """Room-by-room route for a warden: the walkable cell nearest each
        room centre on the floor, visited nearest-first."""
        env = self.environment
        targets = []
        for (f, name), (x0, y0, x1, y1) in env.rooms.items():
            if f != floor or "stair" in name.lower():
                continue
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            cells = [(floor, x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)
                     if env.is_walkable((floor, x, y))
                     and (floor, x, y) not in env.stair_flights]
            if cells:
                targets.append(min(cells, key=lambda c: (c[1] - cx) ** 2 + (c[2] - cy) ** 2))
        route, here = [], start
        while targets:
            nxt = min(targets, key=lambda c: abs(c[1] - here[1]) + abs(c[2] - here[2]))
            targets.remove(nxt)
            route.append(nxt)
            here = nxt
        return route

    def _quake_reports(self):
        """Earthquake: emergency services come only when someone calls.
        Fire -> fire and rescue trucks; trapped / missing / dead people ->
        search & rescue team; injured people -> ambulances."""
        b, e, h = self.brigade, self.ems, self.hazard
        t = self.elapsed
        # A fire after the rescue team was sent: report it, fire engines come.
        if b is not None and b.dispatched and b.rescue_only and h.ignited and h.fire \
                and h.ignition_age >= 10.0:
            b.fire_reported(t)
        if (b is None or b.dispatched) and (e is None or e.dispatched):
            return
        if t < h.shake_end:
            return                      # calls go out once the shaking stops
        rescue, injured = None, None
        if h.ignited and h.fire and h.ignition_age >= 10.0:
            rescue = "fire reported"
        for a in self.agents:
            if rescue is None:
                if a.sheltering:
                    rescue = "call from people trapped in a room"
                elif a.pinned and (a.reported or (a.pinned_time is not None and
                                   t >= a.pinned_time + getattr(a, "report_delay", 0.0))):
                    rescue = "person trapped under debris reported"
                elif a.reported and not a.evacuated and not a.casualty:
                    rescue = "injured person reported inside"
                elif not a.evacuated and t >= h.shake_end + MISSING_AFTER:
                    rescue = "people missing at the assembly point"
            if injured is None and a.evacuated and (a.injured or a.fell):
                injured = "injured people at the assembly point"
        if rescue and b is not None and not b.dispatched:
            b.dispatch(t, rescue, rescue_only=rescue != "fire reported")
        if e is not None and not e.dispatched and (rescue or injured):
            e.dispatch(t, rescue or injured)

    def _apply_strikes(self, snapshot):
        """Falling objects that landed this step hit whoever is there."""
        hz = self.hazard
        # Someone standing in a doorway or on a stair cell when it is damaged
        # keeps it passable (the door cannot jam shut on them).
        if hz.jammed or hz.collapsed:
            here = {a.cell for a in snapshot if not a.evacuated and a.in_lift is None}
            for c in list(hz.jammed & here):
                hz.jammed.discard(c)
                hz.jammed_total -= 1
            for c in list(hz.collapsed & here):
                hz.collapsed.discard(c)
        if not hz.new_falls:
            return
        where = {}
        for a in snapshot:
            if not a.evacuated and a.in_lift is None and a.carried_by is None:
                where.setdefault(a.cell, []).append(a)
        for cell, kind in hz.new_falls:
            people = [(a, 1.0) for a in where.get(cell, [])]
            if people:
                hz.occupied_block(cell)          # debris lies around them
            if kind == "heavy":
                f, x, y = cell
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx or dy:
                            people += [(a, HEAVY_SPREAD) for a in where.get((f, x + dx, y + dy), [])]
            for a, share in people:
                if a.casualty:
                    continue
                minor, serious, fatal = STRIKE_INJURY[kind]
                protect = a.protection
                u = self.rng.random()
                scale = (1.0 - protect) * share
                if u < fatal * scale:
                    hurt = "fatal"
                elif u < (fatal + serious) * scale:
                    hurt = "serious"
                elif u < (fatal + serious + minor) * scale:
                    hurt = "minor"
                else:
                    hurt = None
                trapped = self.rng.random() < STRIKE_TRAP.get(kind, 0.0) * share * \
                    (1.0 - TRAP_COVER_EFFECT * protect)
                before = (a.trauma, a.pinned)
                a.struck(hurt, kind, heavy=kind in ("heavy", "shelf"), trapped=trapped)
                if a.pinned and not hasattr(a, "report_delay"):
                    a.report_delay = self.rng.uniform(*REPORT_DELAY)
                what = {"tiles": "ceiling tiles", "fixture": "a light fixture",
                        "heavy": "a section of ceiling", "shelf": "a toppling shelf"}[kind]
                self.quake_strikes.append((round(self.elapsed, 1), a.id, kind, hurt,
                                           protect > 0, bool(a.pinned)))
                if (a.trauma, a.pinned) != before:       # log only a change for the worse
                    cover = " (was taking cover)" if protect > 0 else ""
                    text = {"minor": "slightly injured", "serious": "seriously injured",
                            "fatal": "killed", None: "caught"}[hurt]
                    pinned = " - TRAPPED under it, needs rescue" if a.pinned else ""
                    self.event_log.append(f"{self.elapsed:6.1f}s Occupant {a.id} {text} by "
                                          f"{what}{cover}{pinned}")

    def on_evacuated(self, agent):
        x, y = agent.cell[1], agent.cell[2]
        side = "West" if x <= 0 else "East"
        step_out = -1.2 if side == "West" else 1.2
        agent.outside_pos = [x + step_out, float(y)]
        if (agent.injured or agent.rescued) and self.scenario in ("Fire", "Earthquake"):
            # Patients go to the triage area to be seen by paramedics.
            agent.patient = True
            if agent.rescued and agent.incapacitated and self.ems is not None \
                    and self.ems.crew_on_scene():
                # Cannot walk: laid down outside the exit, where paramedics
                # collect them with a stretcher.
                agent.outside_goal = tuple(agent.outside_pos)
                agent.outside_route = []
                agent.treatment_state = "at exit"
                agent.wait_start = self.elapsed
                return
            if self.ems is not None:
                goal = self.ems.triage_spot()
            else:
                angle = agent.id * 2.39996
                goal = (TRIAGE_POINT[0] + 2.0 * math.cos(angle),
                        TRIAGE_POINT[1] + 2.0 * math.sin(angle))
        else:
            gx, gy = ASSEMBLY_POINTS[side]
            # Spread people out around the meeting point (deterministic).
            angle = agent.id * 2.39996
            radius = 1.0 + (agent.id % 7) * 0.55
            goal = (gx + radius * math.cos(angle), gy + radius * math.sin(angle))
        agent.outside_goal = goal
        # Walk around the building, never through it.
        agent.outside_route = outside_route(self.environment,
                                            agent.outside_pos, goal)[1:]

    def _update_outside(self, dt):
        # Earthquake / aftershock: everyone outside crouches where they are.
        outside_shaking = hasattr(self.hazard, "ground_level") and \
            self.hazard.ground_level()[0] >= OUTSIDE_COVER_G
        for a in self.agents:
            if a.evacuated:
                a.outside_cover = outside_shaking and not a.on_stretcher and not a.hospital
            if (a.outside_pos is None or a.outside_goal is None
                    or a.on_stretcher or a.hospital or a.recovered):
                continue
            if outside_shaking:
                continue
            if not a.outside_route or tuple(a.outside_route[-1]) != tuple(a.outside_goal):
                a.outside_route = outside_route(self.environment, a.outside_pos,
                                                a.outside_goal)[1:]
            target = a.outside_route[0]
            dx = target[0] - a.outside_pos[0]
            dy = target[1] - a.outside_pos[1]
            d = math.hypot(dx, dy)
            step = a.walk_speed * 0.8 * dt
            if d <= max(step, 0.05):
                a.outside_pos = [float(target[0]), float(target[1])]
                if len(a.outside_route) > 1:
                    a.outside_route.pop(0)
                continue
            a.outside_pos[0] += dx / d * step
            a.outside_pos[1] += dy / d * step

    def _log_transitions(self, before):
        for agent in self.agents:
            injured, incapacitated, casualty, evacuated, waiting, fell = before[agent.id]
            t = f"{self.elapsed:6.1f}s"
            struck = getattr(agent, "trauma", 0) > 0
            if agent.casualty and not casualty:
                if not (struck and agent.immobile_cause == "struck"):
                    self.event_log.append(f"{t} Occupant {agent.id} became a casualty")
            elif agent.recovered and agent.id not in self._recovered_logged:
                self._recovered_logged.add(agent.id)
                self.event_log.append(f"{t} Body of occupant {agent.id} recovered")
            elif agent.rescued and not evacuated and agent.evacuated:
                who = "the rescue team" if self.scenario == "Earthquake" else "firefighters"
                self.event_log.append(f"{t} Occupant {agent.id} rescued by {who}")
            elif agent.incapacitated and not incapacitated:
                if agent.immobile_cause != "struck":      # already logged when hit
                    cause = "fell and cannot move" if agent.immobile_cause == "fall" \
                        else "collapsed from smoke"
                    self.event_log.append(f"{t} Occupant {agent.id} {cause}")
            elif agent.awaiting_rescue and not waiting:
                self.event_log.append(f"{t} Occupant {agent.id} waiting for rescue at stairs")
            elif agent.fell and not fell:
                self.event_log.append(f"{t} Occupant {agent.id} fell")
            elif agent.injured and not injured and not struck:
                self.event_log.append(f"{t} Occupant {agent.id} injured")
        for a in self.agents:
            if a.sheltering and not a.shelter_reported:
                a.shelter_reported = True
                room = self.environment.room_at(a.cell) or "corridor"
                self.event_log.append(
                    f"{self.elapsed:6.1f}s Emergency call: occupant {a.id} trapped in "
                    f"{room}, floor {a.cell[0] + 1} - sheltering, door closed")
        for text in getattr(self.hazard, "sprinkler_events", ()):
            self.event_log.append(f"{self.elapsed:6.1f}s {text}")
        if getattr(self.hazard, "sprinkler_events", None):
            self.hazard.sprinkler_events.clear()
        reached = getattr(self.hazard, "floors_reached", None)
        if reached is not None and len(reached) > len(self._fire_floors_logged):
            names = getattr(self.hazard, "FLOOR_NAMES", ())
            for f in sorted(reached - self._fire_floors_logged):
                label = names[f].title() if f < len(names) else f"Floor {f + 1}"
                self.event_log.append(
                    f"{self.elapsed:6.1f}s FIRE SPREAD TO {label.upper()} "
                    "(through windows / floor openings)")
            self._fire_floors_logged = set(reached)
        if self.brigade is not None:
            # Incident-command messages (dispatch, size-up, tactics, search).
            for text in self.brigade.pop_events():
                self.event_log.append(f"{self.elapsed:6.1f}s {text}")
        if self.ems is not None:
            for text in self.ems.pop_events():
                self.event_log.append(f"{self.elapsed:6.1f}s {text}")
        if len(self.event_log) > 200:
            del self.event_log[:-200]

    # -------------------------------------------------
    # COUNTS
    # -------------------------------------------------

    @property
    def evacuated(self):
        return sum(a.evacuated for a in self.agents)

    @property
    def sheltered(self):
        return sum(a.sheltered for a in self.agents)

    @property
    def safe_count(self):
        return self.evacuated + self.sheltered

    @property
    def casualties(self):
        return sum(a.casualty for a in self.agents)

    @property
    def incapacitated(self):
        """Alive inside and unable to move (casualties counted separately)."""
        return sum(a.incapacitated and not a.casualty and not a.evacuated
                   for a in self.agents)

    @property
    def injured(self):
        """Injured SURVIVORS: injured at some point but alive.
        Casualties (deaths) are counted separately, never as injured."""
        return sum(a.injured and not a.casualty for a in self.agents)

    @property
    def recovered(self):
        """Bodies of casualties brought out by firefighters."""
        return sum(a.recovered for a in self.agents)

    @property
    def trapped(self):
        return sum(a.status == "trapped" and not a.evacuated for a in self.agents)

    @property
    def awaiting_rescue(self):
        return sum(a.awaiting_rescue and not a.evacuated and not a.casualty
                   for a in self.agents)

    @property
    def rescued(self):
        return sum(a.rescued for a in self.agents)

    @property
    def falls(self):
        return sum(a.fell for a in self.agents)

    @property
    def pre_evacuation(self):
        return sum(a.status == "pre_evacuation" for a in self.agents)

    @property
    def remaining(self):
        """Occupants still inside and alive (includes incapacitated)."""
        return len(self.agents) - self.safe_count - self.casualties

    @property
    def active(self):
        """Occupants still inside who can still move."""
        return sum(
            not a.evacuated and not a.sheltered
            and not a.casualty and not a.incapacitated
            for a in self.agents
        )

    # -------------------------------------------------
    # PERFORMANCE INDICATORS
    # -------------------------------------------------

    @property
    def average_density(self):
        return self.remaining / self._walkable_cell_count

    def _current_peak_density(self):
        counts = {}
        for agent in self.agents:
            if not agent.evacuated and not agent.sheltered and not agent.casualty:
                counts[agent.cell] = counts.get(agent.cell, 0) + 1
        return max(counts.values(), default=0)

    # Area of the 3 x 3 cell window used for crowd density (m^2).
    DENSITY_WINDOW_AREA = 9 * 0.25

    def _area_density(self, occupancy):
        """Highest persons/m^2 in any 3 x 3 cell window (1.5 m x 1.5 m)."""
        best = 0
        for (f, x, y) in occupancy:
            total = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    total += occupancy.get((f, x + dx, y + dy), 0)
            best = max(best, total)
        return best / self.DENSITY_WINDOW_AREA

    @property
    def peak_local_density(self):
        return max(self.peak_density_observed, self._current_peak_density())

    @property
    def mean_exposure(self):
        """Mean accumulated dose (FED-style) over all occupants."""
        if not self.agents:
            return 0.0
        return sum(a.hazard_exposure for a in self.agents) / len(self.agents)

    @property
    def completion(self):
        return 100.0 * self.safe_count / max(1, len(self.agents))

    @property
    def evacuation_times(self):
        return [a.evacuation_time for a in self.agents
                if a.evacuation_time is not None and not a.rescued]

    @property
    def average_evacuation_time(self):
        """Mean time for occupants who got out on their own."""
        times = self.evacuation_times
        return statistics.mean(times) if times else 0.0

    @property
    def total_evacuation_time(self):
        """Time at which the last occupant left on their own."""
        times = self.evacuation_times
        return max(times) if times else 0.0

    @property
    def mean_panic(self):
        """Mean panic level of occupants still inside and able to move."""
        inside = [a.panic for a in self.agents
                  if not a.evacuated and not a.casualty and not a.incapacitated]
        return statistics.mean(inside) if inside else 0.0

    @property
    def ems_status(self):
        if self.ems is None:
            return "No ambulances in this scenario"
        return self.ems.status

    @property
    def brigade_status(self):
        if self.brigade is None:
            return "No fire brigade in this scenario"
        return self.brigade.status

    def _quake_metrics(self):
        """Earthquake indicators (empty for other scenarios)."""
        h = self.hazard
        if self.scenario != "Earthquake":
            return {}
        strikes = getattr(self, "quake_strikes", [])
        b = self.brigade
        return {
            "eq_peis": h.peis,
            "eq_pga_g": round(h.pga, 3),
            "eq_top_floor_g": round(h.pga * h.amp[-1], 3),
            "eq_shaking_end": round(h.shake_end, 1),
            "eq_shaking_now_g": round(h.quake_level, 3),
            "eq_aftershocks": sum(1 for x in h.shocks
                                  if x[4] == "aftershock" and x[0] <= self.elapsed),
            "objects_fallen": len(h.landed),
            "furniture_toppled": len(h.toppled),
            "spots_blocked": len(h.blocked_debris),
            "doors_jammed": h.jammed_total,
            "doors_still_jammed": len(h.jammed),
            "rooms_with_jammed_doors": len(h.jammed_rooms),
            "stair_flights_destroyed": len(h.collapsed),
            "people_hit_by_objects": len({x[1] for x in strikes}),
            "injured_by_objects": len({x[1] for x in strikes if x[3] is not None}),
            "hit_while_covered": sum(1 for x in strikes if x[4]),
            "fell_during_shaking": sum(1 for a in self.agents if a.shake_fall),
            "took_cover": sum(1 for a in self.agents if a.cover_time > 0),
            "pinned_under_debris": sum(1 for a in self.agents if a.was_pinned),
            "freed_by_occupants": sum(1 for a in self.agents if a.freed_by_occupants),
            "obstructions_cleared_by_occupants": sum(
                1 for c, t in h.civ_tasks.items() if t[1] and t[2] >= t[0]),
            "obstructions_cleared": sum(getattr(ff, "forced", 0) for ff in b.firefighters) if b else 0,
            "power_cut_time": round(h.power_cut_time, 1) if h.power_cut_time is not None else None,
            "fire_after_quake": bool(h.ignited),
            "fire_ignition_time": round(h.ignition_time, 1) if h.ignited else None,
            "hazus_fire_chance": round(h.hazus_probability, 5),
        }

    def metrics(self):
        """Snapshot of all performance indicators (from agent states)."""
        b = self.brigade
        return {
            "time": round(self.elapsed, 2),
            "total": len(self.agents),
            "evacuated": self.evacuated,
            "rescued": self.rescued,
            "remaining": self.remaining,
            "pre_evacuation": self.pre_evacuation,
            "trapped": self.trapped,
            "awaiting_rescue": self.awaiting_rescue,
            "injured": self.injured,
            "falls": self.falls,
            "bodies_recovered": self.recovered,
            "incapacitated": self.incapacitated,
            "casualties": self.casualties,
            "completion_percent": round(self.completion, 2),
            "average_evacuation_time": round(self.average_evacuation_time, 2),
            "total_evacuation_time": round(self.total_evacuation_time, 2),
            "mean_exposure": round(self.mean_exposure, 4),
            "peak_local_density": self.peak_local_density,
            "peak_density_per_m2": round(self.peak_area_density, 2),
            "fire_cells": len(getattr(self.hazard, "fire", ())),
            "burnt_cells": len(getattr(self.hazard, "burnt", ())),
            "floors_on_fire": len(getattr(self.hazard, "floors_reached", ())),
            "extinguished_cells": b.extinguished if b else 0,
            "firefighters_inside": b.on_scene if b else 0,
            "brigade_arrival_time": round(b.arrival_time, 1) if b and b.arrival_time < 1e9 else None,
            "areas_searched": len(b.searched) if b else 0,
            "areas_total": len(b.search_points) if b else 0,
            "brigade_mode": b.mode if b else None,
            "ems_arrival_time": (round(self.ems.arrival_time, 1)
                                 if self.ems and self.ems.arrival_time < 1e9 else None),
            "patients": sum(a.patient for a in self.agents),
            "evacuees_checked": self.ems.checked if self.ems else 0,
            "ladder_rescues": (self.brigade.ladder.rescues
                               if self.brigade is not None and self.brigade.ladder else 0),
            "sprinkler_activations": getattr(self.hazard, "sprinkler_activations", 0),
            "cells_put_out_by_sprinklers": len(getattr(self.hazard, "sprinkler_out", ())),
            "people_warned_by_wardens": sum(a.people_warned for a in self.agents if a.warden),
            "lift_users": sum(1 for a in self.agents if a.elevator_phase is not None),
            "rode_lift_down": sum(1 for a in self.agents if a.rode_lift),
            "stuck_in_lift": sum(1 for a in self.agents if a.in_lift is not None and a.in_lift.stuck),
            "started_behind_fire": len(getattr(self, "trapped_start", ())),
            "sheltered_in_place": sum(1 for a in self.agents if a.shelter_reported),
            "time_lost_at_lifts": round(sum(a.used_elevator_time for a in self.agents), 1),
            "bystanders": len(self.city.bystanders),
            "peak_bystanders": self.city.peak_bystanders,
            "patients_treated": self.ems.treated if self.ems else 0,
            "sent_to_hospital": self.ems.to_hospital if self.ems else 0,
            "mean_panic": round(self.mean_panic, 3),
            "people_in_groups": sum(len(g) for g in getattr(self, "groups", ())),
            "time_waiting_for_group": round(sum(a.group_wait for a in self.agents), 1),
            "left_group_behind": sum(1 for a in self.agents if a.left_group),
            "time_slowed_by_counterflow": round(sum(a.counterflow_time for a in self.agents), 1),
            "chair_evacuations": sum(1 for a in self.agents if a.assisted_out),
            "wheelchair_users": sum(1 for a in self.agents if a.mobility_impaired),
            "power_failure_time": (round(self.power_fail_time, 1)
                                   if self.power_fail_time is not None
                                   and self.environment.power_out else None),
            "firefighter_lift_trips": self.lifts.ff_trips,
            "aset_rset": self.aset_rset(),
            "flashovers": int(getattr(self.hazard, "flashed", []).sum())
            if hasattr(self.hazard, "flashed") else 0,
            "peak_room_temp": (round(float(self.hazard.peak_temp.max()), 0)
                               if hasattr(self.hazard, "peak_temp") else None),
            **self._quake_metrics(),
            "bodies_left_in_place": (sum(1 for a in self.agents if a.casualty
                                         and not a.recovered and b is not None
                                         and a.id in b.found)
                                     if int(self.settings.get("leave_bodies", 0)) else 0),
        }