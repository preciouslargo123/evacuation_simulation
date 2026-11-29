import math
import random

from algorithms.pathfinding import astar
from config import BASE_AGENT_SPEED


# =====================================================================
# MODEL PARAMETERS
# ---------------------------------------------------------------------
# Every value below is a documented modelling assumption for an
# educational simulation. None of them is a validated engineering or
# medical value. Spatial scale: 1 grid cell = 0.5 m x 0.5 m.
# =====================================================================

# Pre-movement (time between alarm and starting to evacuate), seconds.
# Lognormal distribution: most people react within ~10-40 s, a few later.
PRE_MOVEMENT_MEDIAN = 20.0
PRE_MOVEMENT_SIGMA = 0.6
PRE_MOVEMENT_MIN = 3.0
PRE_MOVEMENT_MAX = 90.0

# A direct cue (smoke at the occupant, or fire nearby on the same floor)
# shortens the remaining pre-movement time to a few seconds.
CUE_SMOKE_LEVEL = 0.12
CUE_FIRE_RADIUS = 5
CUE_RESPONSE_TIME = (1.0, 3.0)

# Speeds (cells per second). BASE_AGENT_SPEED = 2.4 cells/s = 1.2 m/s.
WALK_SPEED_RANGE = (0.80, 1.20)        # x BASE_AGENT_SPEED
RUN_SPEED_RATIO = (1.40, 1.80)         # running speed / walking speed
RUN_PANIC_THRESHOLD = 0.45             # panic level at which people run
STAIR_SPEED_FACTOR = 0.65              # slower on stair flights
INJURED_SPEED_FACTOR = 0.60
MOBILITY_IMPAIRED_SPEED = 0.45         # x normal walking speed
MIN_SMOKE_SPEED_FACTOR = 0.35          # speed factor in the densest smoke
CROWD_SLOWDOWN_PER_NEIGHBOUR = 0.12    # per nearby occupant (radius 1 cell)
MIN_CROWD_SPEED_FACTOR = 0.30
MAX_STEP = 0.30                        # cells per update (numerical limit)

# Crowd capacity: at most this many occupants may stand in one cell
# (2 per 0.25 m^2 = 8 persons/m^2, i.e. a jammed crowd).
CELL_CAPACITY = 2
CONGESTION_PATIENCE = 2.0              # s before an occupant squeezes in

# Behaviour
PANIC_TIME_CONSTANT = 2.0              # s for panic to adjust
HESITATION_DURATION = (1.0, 3.0)
DISORIENTATION_SMOKE_LEVEL = 0.30
DISORIENTATION_RATE = 0.60             # per s, scaled by excess smoke
DISORIENTATION_DURATION = (2.0, 5.0)
FOLLOW_RADIUS = 3.0
REROUTE_INTERVAL = 3.0
REROUTE_IMPROVEMENT = 0.80             # switch exit if alt cost < 80 %
REPLAN_INTERVAL = 1.0
PERCEPTION_INTERVAL = 0.5

# Falls: running occupants in a crowd or on stairs can trip.
FALL_RATE = 0.020                      # per second, x panic, when at risk
FALL_SERIOUS_PROBABILITY = 0.15        # fall leaves the person unable to move

# --- Lifts (see simulation/elevators.py) ---
# Some people walk to the lifts out of habit. Before the alarm the lifts
# work: a car comes, they ride down and walk out from the ground floor.
# Once the lifts are in fire recall (or have no power) calls are ignored:
# they wait, then give up and take the stairs. They give up at once when
# they see smoke or fire nearby, or when a fire warden tells them.
# Patience (counted only while the lifts are out of service): lognormal,
# median 25 s (assumption). Inside a car the smoke dose is low
# (x LIFT_DOSE_FACTOR) unless the car is stuck near the fire floor.
ELEVATOR_PATIENCE_MEDIAN = 25.0
ELEVATOR_PATIENCE_SIGMA = 0.5
ELEVATOR_PATIENCE_RANGE = (8.0, 90.0)
ELEVATOR_NEAR = 3                      # waits within 3 cells of the lift doors
LIFT_DOSE_FACTOR = 0.3
LIFT_SMOKE_GIVE_UP = 0.30   # smoke level that makes a waiting person abandon a working lift

# --- Groups (families, friends, colleagues) ---------------------------
# Assumptions: members gather before leaving (the group starts when its
# slowest member is ready, plus a short gathering time), take the same exit
# and keep together: someone more than GROUP_GAP cells ahead waits. They
# give up waiting after GROUP_MAX_WAIT s in total, or at once in thick smoke
# or near fire (then each goes on alone).
GROUP_GATHER_TIME = (4.0, 12.0)        # s added to the group's reaction time
GROUP_GAP = 6                          # cells (3 m)
GROUP_MAX_WAIT = 30.0                  # s
GROUP_SMOKE_LEAVE = 0.30

# --- Counterflow on the stairs ---------------------------------------
# Firefighters climbing a stair slow the people coming down (and the
# reverse, see responders.py). Assumed: -25 % per firefighter within
# COUNTERFLOW_RADIUS cells, at most -50 %.
COUNTERFLOW_RADIUS = 3
COUNTERFLOW_PER_PERSON = 0.25
COUNTERFLOW_MIN = 0.50

# --- Evacuation chair (wheelchair users above the ground floor) -------
# A fire warden who has finished the sweep brings a wheelchair user waiting
# at a stair landing down in an evacuation chair (assumed 0.5 m/s on the
# stairs, 0.8 m/s on the level).
EVAC_CHAIR_STAIR_SPEED = 1.0           # cells/s
EVAC_CHAIR_LEVEL_SPEED = 1.6           # cells/s

# --- Power failure at night (emergency lighting only) ----------------
# Assumed: 20 % slower walking and 1.5x more disorientation in smoke.
DARK_SPEED_FACTOR = 0.80
DARK_DISORIENTATION_FACTOR = 1.5

# --- Fire wardens ---
# Trained staff (one per floor): react quickly, stay calm, sweep the rooms
# of their floor and tell everyone they reach to leave now and use the
# stairs, then evacuate themselves. They abandon the sweep in smoke.
WARDEN_REACTION = (3.0, 8.0)           # s after the alarm
WARDEN_VOICE_RADIUS = 6.0              # cells (3 m) - people they reach
WARDEN_ABORT_SMOKE = 0.30
WARNED_RESPONSE = (1.0, 3.0)           # s for a warned person to set off

# --- Shelter in place ---
# When fire cuts off every way out, a trapped person moves to the safest
# room they can still reach (least smoke, furthest from the fire, ideally
# by a window), closes the door, calls the emergency number (so the fire
# brigade knows where they are) and signals from the window - the advice
# fire services give (e.g. US Fire Administration / NFPA "if you can't get
# out"). They close the room's doors: the fire model then lets only a
# little smoke through those doors and stops the fire there until it burns
# through (see hazards/fire.py, CLOSED_DOOR_FACTOR). Staying low by the
# window also lowers their dose rate (x SHELTER_DOSE_FACTOR, assumption).
SHELTER_DOSE_FACTOR = 0.4          # staying low, near the window, gaps sealed
SHELTER_SEARCH_CELLS = 500         # cells searched for a shelter
SHELTER_FIRE_LIMIT = 2             # leave the shelter if fire gets this close

# --- Unaware occupants ---
# Some people do not notice the alarm or the fire at first (closed meeting
# room or restroom, headphones, absorbed in work). Until UNAWARE time has
# passed they ignore the alarm and faint smoke - but not flames close by or
# thick smoke. Often they set off too late, when the fire has grown across
# their way out.
UNAWARE_TIME = (30.0, 90.0)        # s after the alarm (assumption)
UNAWARE_SMOKE_LEVEL = 0.30         # smoke this thick is noticed even so

# --- Crawling under smoke ---
# In thick smoke people drop low, where the air is cleaner: slower, but a
# smaller dose (cf. "stay low" guidance; factors are assumptions).
CRAWL_SMOKE_LEVEL = 0.30            # layer down to ~1.5 m: people drop and crawl
CRAWL_SPEED_FACTOR = 0.45
CRAWL_DOSE_FACTOR = 0.50

# Fractional effective dose (FED-style) accumulation, per second.
# Dose 1.0 = incapacitation for an occupant of median susceptibility.
SMOKE_DOSE_RATE = 1.0 / 25.0           # at smoke concentration 1.0
FIRE_DOSE_RATE = 1.0 / 4.0             # standing in a burning cell
RADIANT_DOSE_RATE = 1.0 / 40.0         # per adjacent burning cell
LYING_DOSE_FACTOR = 0.40               # lying below the smoke layer
CARRIED_DOSE_FACTOR = 0.50             # carried out by a firefighter
SUSCEPTIBILITY_SIGMA = 0.25            # spread of individual thresholds
INJURY_FRACTION = 0.30                 # injured at 30 % of threshold
FATAL_MULTIPLIER = 2.0                 # casualty at 2 x threshold

# Heat from the room's hot layer (convected heat), ISO 13571 / Purser:
# time to incapacitation t = 5e7 * T^-3.4 minutes (T in C), so the heat
# FED grows at 1 / t per minute. Negligible below ~40 C, about 4 min at
# 120 C, under a minute at 200 C and seconds near flashover.
HEAT_FED_MIN_TEMP = 40.0


# --- Smoke layer (two-zone picture) --------------------------------
# Hot smoke collects under the ceiling and the layer grows downwards. The
# smoke concentration of a cell (0..1) is read as how far the layer has
# come down: interface height = CEILING_M * (1 - c / LAYER_FULL_SMOKE),
# so at c = 0.6 the smoke reaches the floor. A person whose head is above
# the interface breathes the layer; below it they get only a small share
# (BELOW_LAYER_SHARE) of its smoke and heat. Heads: standing 1.6 m,
# crawling 0.5 m, lying 0.3 m, carried 1.3 m. (Assumed values.)
CEILING_M = 3.0
LAYER_FULL_SMOKE = 0.6
BELOW_LAYER_SHARE = 0.10
IN_LAYER_HEAT = 0.85                # share of the layer's temperature rise in the layer
BELOW_LAYER_HEAT = 0.15
HEAD_HEIGHT = {"standing": 1.6, "crawling": 0.5, "lying": 0.3, "carried": 1.3}

# --- Seeing exit signs in smoke (Jin 1978) ---------------------------
# Visibility of a lit exit sign V = K / Cs with K = 8; Cs = SMOKE_EXTINCTION
# x concentration at eye level (assumed mapping). Below SIGNS_VISIBLE_M
# people cannot see the next sign and may lose their way; if they can see
# someone heading out within their visibility they follow them, otherwise
# they feel along the walls.
SMOKE_EXTINCTION = 2.0              # 1/m at concentration 1.0

# Visitors know only the entrance they came in by (the main, west entrance);
# they take another exit only if they can see it close by, or a warden tells them.
# Earthquake: Drop, Cover and Hold (PHIVOLCS / NDRRMC drill procedure)
# Shaking at or above DCH_TRIGGER_G makes people drop and take cover where
# they are: under a desk or table if one is next to them (best protection),
# otherwise crouched against an inside wall covering head and neck; on a
# stair they crouch and hold the handrail. Protection = share of the injury
# risk from falling objects removed [A].
DCH_TRIGGER_G = 0.05
DCH_DROP_TIME = 1.5                    # s to get down and under cover
# People first need a moment to recognise that it is an earthquake (startle,
# looking around); meanwhile they are still on their feet. Lognormal,
# median 1.5 s, capped at 5 s [A].
RECOGNISE_MEDIAN = 1.5
RECOGNISE_SIGMA = 0.6
RECOGNISE_MAX = 5.0
# With the earthquake alarm already sounding they react faster [A].
ALARM_RECOGNISE_MEDIAN = 0.8
ALARM_RECOGNISE_MAX = 2.5
COVER_UNDER_TABLE = 0.90
COVER_AGAINST_WALL = 0.50
COVER_ON_STAIRS = 0.30
COVER_FURNITURE = ("desk", "table", "conference_table", "reception_desk")
# People who stay on their feet in strong shaking may fall: rate per second
# rises with the floor acceleration above STAND_LIMIT_G (PEIS VII: "difficult
# to stand in upper floors"; VIII: "difficult to stand even outdoors") [A].
STAND_LIMIT_G = 0.15
SHAKE_FALL_RATE = 0.06                 # per s per g above the limit
SHAKE_FALL_INJURY = 0.50               # share of those falls that injure
SHAKE_FALL_SERIOUS = 0.10              # share that leave them unable to move
RUN_IN_SHAKING_SPEED = 0.5             # those who try to run while it shakes
QUAKE_REACTION = (1.0, 4.0)            # s to stand up once the shaking stops

VISITOR_ENTRANCE = "West"
VISITOR_SIGHT_CELLS = 24            # 12 m
SIGN_K = 8.0
SIGNS_VISIBLE_M = 5.0
LOST_RATE = 0.35                    # per s at zero visibility


def layer_interface(c):
    """Height (m) of the smoke layer's lower edge for concentration c."""
    return CEILING_M * (1.0 - min(1.0, max(0.0, c) / LAYER_FULL_SMOKE))


def visibility_m(c_eye):
    """Distance (m) at which a lit exit sign can be seen (Jin)."""
    cs = SMOKE_EXTINCTION * max(0.0, c_eye)
    return 99.0 if cs < 1e-6 else min(99.0, SIGN_K / cs)


def heat_fed_rate(temp_c):
    """Convected-heat FED per second at air temperature temp_c (C)."""
    if temp_c < HEAT_FED_MIN_TEMP:
        return 0.0
    minutes = 5.0e7 * temp_c ** -3.4
    return 1.0 / (minutes * 60.0)


def normalize_cell(cell):
    """Convert a 2D coordinate to (floor, x, y)."""
    if len(cell) == 2:
        return (0, int(cell[0]), int(cell[1]))

    return (int(cell[0]), int(cell[1]), int(cell[2]))


def exit_group(cell):
    """Exits on the same facade form one group (e.g. 'West', 'East')."""
    return "West" if cell[1] == 0 else "East"


# =====================================================================
# SHARED MOVEMENT
# =====================================================================
class MobileAgent:
    """
    Path following on the floor-aware grid, shared by occupants and
    firefighters: stair transitions, wall checks, cell capacity and
    light crowd steering. Subclasses decide WHERE to go; this class
    only decides HOW to move along self.path.
    """

    uses_capacity = True

    def _init_motion(self, cell):
        self.cell = cell
        self.position = [float(cell[0]), float(cell[1]), float(cell[2])]
        self.path = []
        self.congestion_timer = 0.0
        self.distance_travelled = 0.0

    def on_level_cell(self):
        return abs(self.position[0] - round(self.position[0])) < 1e-6

    def logical_cell(self):
        """The grid cell the agent is in (kept fixed while between floors)."""
        if not self.on_level_cell():
            return self.cell
        return (
            round(self.position[0]),
            round(self.position[1]),
            round(self.position[2])
        )

    @staticmethod
    def _transition_origin(environment, target, position):
        """
        During a floor change, return the stair cell on the other side of
        the link (the cell the agent is coming from), i.e. the cell
        linked to target on a different floor that is closest to position.
        """
        links = getattr(environment, "stair_links", {})
        options = [c for c in links.get(target, ()) if c[0] != target[0]]
        if not options:
            return (round(position[0]), round(position[1]), round(position[2]))
        return min(
            options,
            key=lambda c: (
                (c[0] - position[0]) ** 2
                + (c[1] - position[1]) ** 2
                + (c[2] - position[2]) ** 2
            )
        )

    def _move_cell(self, occupancy, new_cell):
        if occupancy is not None and self.uses_capacity and new_cell != self.cell:
            occupancy[self.cell] = max(0, occupancy.get(self.cell, 1) - 1)
            occupancy[new_cell] = occupancy.get(new_cell, 0) + 1
        self.cell = new_cell

    def advance(self, dt, environment, speed, occupancy=None,
                other_agents=(), goals=()):
        """
        Move along self.path at `speed` cells/s.
        Returns "goal" if a cell in `goals` was reached, "blocked" if
        waiting for a full cell, otherwise None.
        """
        if not self.path:
            return None

        current = self.cell
        target = normalize_cell(self.path[0])
        df = target[0] - self.position[0]
        dx = target[1] - self.position[1]
        dy = target[2] - self.position[2]
        dist = math.sqrt(df * df + dx * dx + dy * dy)

        if dist < 0.20:
            self.position = [float(target[0]), float(target[1]), float(target[2])]
            self._move_cell(occupancy, target)
            self.path.pop(0)
            if target in goals:
                return "goal"
            if not self.path:
                return None
            current = target
            target = normalize_cell(self.path[0])
            df = target[0] - self.position[0]
            dx = target[1] - self.position[1]
            dy = target[2] - self.position[2]
            dist = math.sqrt(df * df + dx * dx + dy * dy)

        if dist < 1e-8:
            return None

        gf, gx, gy = df / dist, dx / dist, dy / dist

        # Crowd capacity: wait if the next cell is full.
        if (
            occupancy is not None
            and self.uses_capacity
            and target != current
            and occupancy.get(target, 0) >= CELL_CAPACITY
            and self.congestion_timer < CONGESTION_PATIENCE
        ):
            self.congestion_timer += dt
            return "blocked"
        self.congestion_timer = 0.0

        step = min(speed * dt, MAX_STEP)
        in_transition = target[0] != current[0] or not self.on_level_cell()

        if in_transition:
            # Floor change: straight line; the logical cell stays on one
            # of the two linked stair cells.
            candidate = [
                self.position[0] + gf * step,
                self.position[1] + gx * step,
                self.position[2] + gy * step
            ]
            if abs(candidate[0] - target[0]) < 0.5:
                candidate_cell = target
            else:
                candidate_cell = self._transition_origin(environment, target, candidate)
        else:
            # Same-floor move with light lateral repulsion from others.
            rx = ry = 0.0
            for other in other_agents:
                if (
                    other is self
                    or getattr(other, "evacuated", False)
                    or getattr(other, "casualty", False)
                    or round(other.position[0]) != round(self.position[0])
                ):
                    continue
                ox = self.position[1] - other.position[1]
                oy = self.position[2] - other.position[2]
                separation = math.hypot(ox, oy)
                if 1e-5 < separation < 0.48:
                    strength = (0.48 - separation) / 0.48
                    rx += (ox / separation) * strength
                    ry += (oy / separation) * strength

            lateral = rx * (-gy) + ry * gx
            vx = gx - 0.22 * lateral * gy
            vy = gy + 0.22 * lateral * gx
            magnitude = max(math.hypot(vx, vy), 1e-8)
            vx /= magnitude
            vy /= magnitude

            candidate = [self.position[0],
                         self.position[1] + vx * step,
                         self.position[2] + vy * step]
            candidate_cell = (round(candidate[0]), round(candidate[1]),
                              round(candidate[2]))

            # Steering must not leave the route's two cells.
            if candidate_cell not in (current, target):
                candidate = [self.position[0],
                             self.position[1] + gx * step,
                             self.position[2] + gy * step]
                candidate_cell = (round(candidate[0]), round(candidate[1]),
                                  round(candidate[2]))

        standing_in_blockage = not environment.is_walkable(current)

        if (
            environment.is_walkable(candidate_cell)
            or candidate_cell == target
            or standing_in_blockage
        ):
            moved = math.sqrt(sum((c - p) ** 2 for c, p in zip(candidate, self.position)))
            self.position = candidate
            self.distance_travelled += moved
            self._move_cell(occupancy, candidate_cell)

        for goal in goals:
            if (
                self.cell[0] == goal[0]
                and self.on_level_cell()
                and math.hypot(self.position[1] - goal[1],
                               self.position[2] - goal[2]) <= 0.28
            ):
                self.cell = goal
                return "goal"
        return None


# =====================================================================
# OCCUPANT
# =====================================================================
class Occupant(MobileAgent):
    """
    Building occupant (autonomous evacuating agent).

    status  - outcome category used for statistics:
              pre_evacuation, evacuating, trapped, awaiting_rescue,
              incapacitated, casualty, evacuated
    state   - visible behaviour label (Waiting, Walking, Running,
              Hesitating, Disoriented, Following, Congested, Rerouting,
              Trapped, Awaiting rescue, Escorted, Being carried,
              Incapacitated, Casualty, Safe)
    """

    def __init__(self, cell, agent_id=0, speed_multiplier=1.0, behaviour=None,
                 rng=None, mobility_impaired=False, elevator_user=False):
        cell = normalize_cell(cell)

        # Each simulation passes its own random-number generator, so runs
        # are reproducible from their seed regardless of run order.
        self.rng = rng if rng is not None else random

        # Run-level behaviour settings (from the scenario settings).
        behaviour = behaviour or {}
        self.pre_movement_median = float(
            behaviour.get("pre_movement_median", PRE_MOVEMENT_MEDIAN)
        )
        self.alarm_delay = float(behaviour.get("alarm_delay", 0.0))
        self.panic_sensitivity = float(behaviour.get("panic_sensitivity", 1.0))

        self.id = agent_id
        self._init_motion(cell)

        # --- Individual characteristics (randomised once) -------------
        self.mobility_impaired = bool(mobility_impaired)
        self.walk_speed = (
            BASE_AGENT_SPEED
            * self.rng.uniform(*WALK_SPEED_RANGE)
            * speed_multiplier
        )
        self.run_speed = self.walk_speed * self.rng.uniform(*RUN_SPEED_RATIO)
        if self.mobility_impaired:
            self.walk_speed *= MOBILITY_IMPAIRED_SPEED
            self.run_speed = self.walk_speed
        self.speed = self.walk_speed

        # Reaction time = alarm delay + individual pre-movement time.
        # A direct cue (smoke, nearby fire) can override the alarm delay.
        self.reaction_delay = self.alarm_delay + min(
            PRE_MOVEMENT_MAX,
            max(
                PRE_MOVEMENT_MIN,
                self.rng.lognormvariate(
                    math.log(self.pre_movement_median), PRE_MOVEMENT_SIGMA
                )
            )
        )
        self.stress = self.rng.uniform(0.05, 0.35)       # baseline anxiety
        self.hesitancy = self.rng.uniform(0.0, 0.08)     # pauses per second
        self.herding = self.rng.uniform(0.0, 0.60)       # tendency to follow
        self.susceptibility = self.rng.lognormvariate(0.0, SUSCEPTIBILITY_SIGMA)

        # --- Dynamic state --------------------------------------------
        self.time = 0.0
        self.reaction_elapsed = 0.0
        self.cue_received = False

        self.status = "pre_evacuation"
        self.state = "Waiting"
        self.evacuated = False
        self.sheltered = False          # kept for engine compatibility
        self.injured = False
        self.incapacitated = False
        self.casualty = False
        self.immobile_cause = None      # "smoke" or "fall"
        self.fell = False

        # Rescue
        self.awaiting_rescue = False    # waiting at a refuge (stair landing)
        self.carried_by = None          # firefighter carrying this person
        self.escorted_by = None         # firefighter guiding this person
        self.rescued = False
        self.rescue_time = None
        self.recovered = False          # body brought out by firefighters

        self.panic = self.stress
        self.exit_choice = None
        self.replan_timer = self.rng.uniform(0.0, REPLAN_INTERVAL)
        self.reroute_timer = self.rng.uniform(0.0, REROUTE_INTERVAL)
        self.perception_timer = 0.0
        self.hesitation_timer = 0.0
        self.disoriented_timer = 0.0
        self.label_timer = 0.0
        self.label = None

        # Perceived hazard (refreshed every PERCEPTION_INTERVAL)
        self.local_smoke = 0.0
        self.fire_here = False
        self.adjacent_fire = 0
        self.fire_nearby = False

        # Recorded outcomes
        self.dose = 0.0
        self.heat_dose = 0.0            # part of the dose from the hot layer
        self.local_temp = 20.0          # air temperature around the person (C)
        self.layer_rise = 0.0
        self.interface_m = 3.0          # height of the smoke layer's lower edge (m)
        self.in_layer = False
        self.eye_smoke = 0.0
        self.visibility = 99.0          # m, lit exit sign (Jin)
        self.following = None           # person followed when lost in smoke
        self.visitor = False            # only knows the main entrance
        self.knows_building = True
        self.lost_time = 0.0
        self.peak_temp = 20.0
        self.hazard_exposure = 0.0      # = dose, name kept for engine
        self.time_in_smoke = 0.0
        self.start_time = None
        self.evacuation_time = None
        self.injury_time = None
        self.incapacitation_time = None
        self.casualty_time = None
        self.exit_used = None

        # Outside the building: walking to the assembly point or triage
        self.outside_pos = None
        self.outside_goal = None
        self.outside_route = []

        # Medical care (see simulation/medical.py)
        self.patient = False            # needs to be seen by paramedics
        self.triage = None              # "RED", "YELLOW" or "GREEN"
        self.treatment_state = None     # waiting / treating / discharged / ...
        self.treated_time = None
        self.wait_start = None
        self.triage_goal = None          # triage place while carried on a stretcher
        self.checked = False             # assessed by a paramedic at the assembly point
        self.on_stretcher = False
        self.hospital = False           # taken to hospital by ambulance

        # Lifts (see ELEVATOR_*): None / "going" / "waiting" / "done"
        self.elevator_user = bool(elevator_user) and not self.mobility_impaired
        self.elevator_phase = None
        self.elevator_wait = 0.0
        self.elevator_told = False
        self.elevator_patience = min(ELEVATOR_PATIENCE_RANGE[1], max(
            ELEVATOR_PATIENCE_RANGE[0],
            self.rng.lognormvariate(math.log(ELEVATOR_PATIENCE_MEDIAN),
                                    ELEVATOR_PATIENCE_SIGMA)))
        self.used_elevator_time = 0.0   # time lost waiting at the lifts
        self.in_lift = None             # the lift car this person is riding in
        self.rode_lift = False          # got down by lift

        # Fire warden role (set by the engine with make_warden)
        self.warden = False
        self.warden_phase = None        # "sweeping" / "done"
        self.sweep = []                 # cells to visit
        self.warned = False             # told to leave by a warden
        self.people_warned = 0
        self.crawling = False
        self.shelter_cell = None        # where a trapped person takes shelter
        self.sheltering = False         # in the shelter, door closed
        self.shelter_reported = False   # emergency call logged
        self.unaware_until = 0.0        # ignores alarm and cues until then

        # Groups (set by the engine): list of the members (including self)
        self.group = None
        self.group_id = None
        self.group_wait = 0.0           # s spent waiting for the group
        self.left_group = False         # gave up waiting, goes on alone
        self.waiting_for_group = False
        # Counterflow and darkness
        self.in_counterflow = False
        self.counterflow_time = 0.0
        # Evacuation chair
        self.in_chair = False           # being taken down in an evacuation chair
        self.chair_helper = None        # warden coming with a chair
        self.chair_victim = None        # (warden) person being helped
        self.chair_done = False         # (warden) no more chair work
        self.assisted_out = False       # brought out by a warden in a chair
        self.people_assisted = 0
        # Earthquake (set by the engine for earthquake runs)
        self.dch = True                 # drops, covers and holds when it shakes
        self.freeze_type = "freeze"     # if not: "freeze" in place or "run"
        self.covering = False
        self.cover_protection = 0.0
        self.cover_kind = None          # "table" / "wall" / "stairs"
        self.cover_timer = 0.0
        self.cover_time = 0.0           # s spent under cover
        self.stand_up_timer = 0.0
        self.trauma = 0                 # 0 none, 1 minor, 2 serious, 3 fatal
        self.pinned = False             # trapped under debris: needs extrication
        self.was_pinned = False
        self.pinned_time = None
        # Self-help after an earthquake
        self.self_rescue = None         # obstruction they are working on
        self.cant_clear = set()         # obstructions they gave up on
        self.will_help = None           # decided the first time someone needs help
        self.helping = None             # trapped colleague they are helping
        self.help_timer = 0.0
        self.help_scan = 0.0
        self.helpers = set()            # (as a victim) ids of people helping
        self.free_task = None           # [work needed, possible by hand, work done]
        self.free_given_up = False
        self.reported = False           # someone told the rescuers where they are
        self.freed_by_occupants = False
        self.helped_free = 0
        self.shake_fall = False
        self.recognise_left = None      # s until they realise it is an earthquake
        self._speed_hazard = None

        self.last_position = tuple(self.position)

    # -----------------------------------------------------------------
    @property
    def needs_rescue(self):
        """Alive, inside, and unable to get out without help."""
        return (
            not self.evacuated and not self.casualty
            and (self.incapacitated or self.awaiting_rescue
                 or self.status == "trapped")
        )

    # =================================================================
    # PERCEPTION AND HEALTH
    # =================================================================

    def _perceive(self, hazard):
        smoke = getattr(hazard, "smoke", {})
        fire = getattr(hazard, "fire", set())
        floor, x, y = self.cell

        self.local_smoke = float(smoke.get(self.cell, 0.0))
        self.fire_here = self.cell in fire
        self.adjacent_fire = sum(
            1 for n in ((floor, x + 1, y), (floor, x - 1, y),
                        (floor, x, y + 1), (floor, x, y - 1))
            if n in fire
        )
        self.fire_nearby = any(
            f == floor and abs(fx - x) + abs(fy - y) <= CUE_FIRE_RADIUS
            for f, fx, fy in fire
        )
        self.layer_rise = (hazard.layer_temperature(self.cell) - 20.0
                           if hasattr(hazard, "layer_temperature") else 0.0)

    def head_height(self):
        if self.carried_by is not None:
            return HEAD_HEIGHT["carried"]
        if self.incapacitated or self.casualty:
            return HEAD_HEIGHT["lying"]
        return HEAD_HEIGHT["crawling"] if self.crawling else HEAD_HEIGHT["standing"]

    def _breathing(self):
        """Is the head in the smoke layer; smoke share; visibility."""
        self.interface_m = layer_interface(self.local_smoke)
        self.in_layer = self.local_smoke > 0.0 and self.head_height() >= self.interface_m
        share = 1.0 if self.in_layer else BELOW_LAYER_SHARE
        self.eye_smoke = self.local_smoke * share
        self.visibility = visibility_m(self.eye_smoke)
        return share

    def _accumulate_dose(self, dt):
        share = self._breathing()
        rise = getattr(self, "layer_rise", 0.0)
        self.local_temp = 20.0 + rise * (IN_LAYER_HEAT if self.in_layer else BELOW_LAYER_HEAT)
        self.peak_temp = max(self.peak_temp, self.local_temp)
        heat = heat_fed_rate(self.local_temp) if self.in_lift is None else 0.0
        if self.sheltering:
            heat *= SHELTER_DOSE_FACTOR
        self.heat_dose += heat * dt
        self.dose += heat * dt
        # Smoke: only what reaches the person's head (smoke layer).
        smoke_rate = SMOKE_DOSE_RATE * self.local_smoke * share
        # Flames: standing in or next to burning cells.
        flame_rate = RADIANT_DOSE_RATE * self.adjacent_fire + (FIRE_DOSE_RATE if self.fire_here else 0.0)
        if self.carried_by is not None:
            flame_rate *= CARRIED_DOSE_FACTOR
        elif self.incapacitated:
            flame_rate *= LYING_DOSE_FACTOR
        elif self.crawling:
            flame_rate *= CRAWL_DOSE_FACTOR
        if self.sheltering:
            smoke_rate *= SHELTER_DOSE_FACTOR
        rate = smoke_rate + flame_rate

        self.dose += rate * dt
        self.hazard_exposure = self.dose
        if self.local_smoke > 0.05:
            self.time_in_smoke += dt

    def _become_incapacitated(self, cause):
        self.incapacitated = True
        self.immobile_cause = cause
        self.incapacitation_time = self.time
        self.status = "incapacitated"
        self.state = "Incapacitated"
        self.path = []
        self.escorted_by = None

    def _update_health(self):
        threshold = self.susceptibility

        if not self.injured and self.dose >= INJURY_FRACTION * threshold:
            self.injured = True
            self.injury_time = self.time

        if not self.incapacitated and self.dose >= threshold:
            self._become_incapacitated("smoke")

        if not self.casualty and self.dose >= FATAL_MULTIPLIER * threshold:
            self.casualty = True
            self.casualty_time = self.time
            self.status = "casualty"
            self.state = "Casualty"
            self.path = []
            self.awaiting_rescue = False
            self.escorted_by = None

    # =================================================================
    # ROUTE CHOICE
    # =================================================================

    def _route_cost_function(self, hazard):
        fire = getattr(hazard, "fire", set())
        escorted = self.escorted_by is not None

        def cost(cell):
            if cell in fire:
                return math.inf          # never route through flames
            # An escorted person trusts the firefighter and ignores smoke.
            return 0.0 if escorted else hazard.cost_at(cell)

        return cost

    @staticmethod
    def _path_cost(path, cost):
        return len(path) + sum(cost(c) for c in path)

    def _exit_goals(self, environment, group=None):
        group = group or self.exit_choice
        exits = [normalize_cell(e) for e in environment.exits]
        if group is None:
            return exits
        chosen = [e for e in exits if exit_group(e) == group]
        return chosen or exits

    def _refuge_goals(self, environment):
        """Stair landings on this floor that belong to a usable stair core."""
        floor = self.cell[0]
        cells = []
        for core in environment.stair_cores:
            side = core["name"].split()[0].lower()
            if f"{side}_stair" in getattr(environment, "blocked", []):
                continue
            for y in core["lane_a"] + core["lane_b"]:
                for x in (core["west_x"], core["east_x"]):
                    cell = (floor, x, y)
                    if cell in environment.landings and environment.is_walkable(cell):
                        cells.append(cell)
        return cells

    def _wants_refuge(self):
        """Mobility-impaired occupants above ground wait for assisted rescue."""
        return (self.mobility_impaired and self.cell[0] > 0
                and self.escorted_by is None)

    def _nearby_majority_exit(self, other_agents):
        votes = {}
        for other in other_agents:
            if (
                other is self
                or other.exit_choice is None
                or other.status != "evacuating"
                or other.cell[0] != self.cell[0]
            ):
                continue
            d = math.hypot(other.position[1] - self.position[1],
                           other.position[2] - self.position[2])
            if d <= FOLLOW_RADIUS:
                votes[other.exit_choice] = votes.get(other.exit_choice, 0) + 1
        if not votes:
            return None
        return max(sorted(votes), key=votes.get)

    def _choose_exit(self, environment, hazard, other_agents):
        """Initial exit choice: nearest by route cost, or follow others."""
        cost = self._route_cost_function(hazard)
        if self._wants_refuge():
            self.path = astar(self.cell, self._refuge_goals(environment),
                              environment, cost)
            return
        path = astar(self.cell, self._exit_goals(environment, None),
                     environment, cost)
        path = self._visitor_route(environment, cost, path)
        self.exit_choice = exit_group(path[-1]) if path else None
        self.path = path

        leader = self._group_leader()
        if leader is not None and leader.exit_choice and leader.exit_choice != self.exit_choice:
            group_path = astar(self.cell, self._exit_goals(environment, leader.exit_choice),
                               environment, cost)
            if group_path:
                self.exit_choice = leader.exit_choice
                self.path = group_path
            return

        follow_probability = self.herding * (0.5 + 0.5 * self.panic)
        if self.rng.random() < follow_probability:
            crowd_choice = self._nearby_majority_exit(other_agents)
            if crowd_choice and crowd_choice != self.exit_choice:
                follow_path = astar(
                    self.cell, self._exit_goals(environment, crowd_choice),
                    environment, cost
                )
                if follow_path:
                    self.exit_choice = crowd_choice
                    self.path = follow_path
                    self._show("Following", 3.0)

    def _replan(self, environment, hazard):
        # With a rescuer at their side, a person can go where the rescuer
        # clears the way (jammed doors, debris) - see _escort_clearing.
        if self.escorted_by is not None:
            environment.rescuer_pass = True
            try:
                self._replan_inner(environment, hazard)
            finally:
                environment.rescuer_pass = False
            return
        self._replan_inner(environment, hazard)

    def _replan_inner(self, environment, hazard):
        cost = self._route_cost_function(hazard)
        if self._wants_refuge():
            self.path = astar(self.cell, self._refuge_goals(environment),
                              environment, cost)
            return
        self.path = astar(self.cell, self._exit_goals(environment),
                          environment, cost)
        if not self.path and self.exit_choice is not None:
            # Own exit unreachable: try any exit.
            self.path = astar(self.cell, self._exit_goals(environment, None),
                              environment, cost)
            if self.path:
                self.exit_choice = exit_group(self.path[-1])
                self._show("Rerouting", 2.0)
        self.self_rescue = None
        if not self.path and hasattr(hazard, "civilian_work") and not self.mobility_impaired \
                and not environment.rescuer_pass:
            # Earthquake: no way out - but maybe only a jammed door or a pile
            # of debris is in the way. Try to get through it themselves.
            environment.rescuer_pass = True
            try:
                route = astar(self.cell, self._exit_goals(environment, None), environment, cost)
            finally:
                environment.rescuer_pass = False
            block = next((normalize_cell(c) for c in route
                          if hazard.obstruction(normalize_cell(c)) is not None), None)
            if route and block is not None and block not in self.cant_clear:
                self.path = route
                self.self_rescue = block

    def _consider_reroute(self, environment, hazard):
        """Switch to the other exit group if it is clearly better."""
        if not self.path or self.exit_choice is None or self._wants_refuge():
            return
        cost = self._route_cost_function(hazard)
        current_cost = self._path_cost(self.path, cost)
        other = "East" if self.exit_choice == "West" else "West"
        others = [e for e in environment.exits if exit_group(e) == other]
        if not others:
            return
        alt = astar(self.cell, others, environment, cost)
        if alt and not self.knows_building and self._visitor_route(environment, cost, alt) is not alt:
            return                       # a visitor doesn't know that way
        if alt and self._path_cost(alt, cost) < REROUTE_IMPROVEMENT * current_cost:
            self.exit_choice = other
            self.path = alt
            self._show("Rerouting", 2.0)

    # =================================================================
    # BEHAVIOUR HELPERS
    # =================================================================

    def _show(self, label, duration):
        self.label = label
        self.label_timer = duration

    def _update_panic(self, dt, crowd):
        hazard_drive = (
            0.60 * self.local_smoke
            + (0.25 if self.fire_nearby else 0.0)
            + 0.05 * crowd
            + (0.15 if self.injured else 0.0)
        )
        if self.escorted_by is not None:
            hazard_drive *= 0.4          # a firefighter's presence calms
        target = self.stress + self.panic_sensitivity * hazard_drive
        target = max(0.0, min(1.0, target))
        blend = min(1.0, dt / PANIC_TIME_CONSTANT)
        self.panic += (target - self.panic) * blend

    def _crowd_count(self, other_agents):
        count = 0
        for other in other_agents:
            if (
                other is self
                or other.evacuated
                or other.casualty
                or round(other.position[0]) != round(self.position[0])
            ):
                continue
            if (abs(other.position[1] - self.position[1]) < 1.0
                    and abs(other.position[2] - self.position[2]) < 1.0):
                count += 1
        return count

    def _effective_speed(self, environment, crowd):
        base = (self.run_speed if self.panic >= RUN_PANIC_THRESHOLD
                else self.walk_speed)
        smoke_factor = max(MIN_SMOKE_SPEED_FACTOR,
                           1.0 - (1.0 - MIN_SMOKE_SPEED_FACTOR) * self.local_smoke)
        crowd_factor = max(MIN_CROWD_SPEED_FACTOR,
                           1.0 - CROWD_SLOWDOWN_PER_NEIGHBOUR * crowd)
        stair_factor = (STAIR_SPEED_FACTOR
                        if self.cell in getattr(environment, "stair_flights", ())
                        else 1.0)
        injury_factor = INJURED_SPEED_FACTOR if self.injured else 1.0
        crawl_factor = CRAWL_SPEED_FACTOR if self.crawling else 1.0
        counter = 1.0
        self.in_counterflow = False
        if stair_factor < 1.0:
            f, x, y = self.cell
            n = sum(1 for (ff, fx, fy) in getattr(environment, "ff_on_stairs", ())
                    if ff == f and abs(fx - x) + abs(fy - y) <= COUNTERFLOW_RADIUS)
            if n:
                counter = max(COUNTERFLOW_MIN, 1.0 - COUNTERFLOW_PER_PERSON * n)
                self.in_counterflow = True
        dark = DARK_SPEED_FACTOR if getattr(environment, "power_out", False) else 1.0
        debris = 1.0
        hz = self._speed_hazard
        if hz is not None and hasattr(hz, "speed_factor"):
            debris = hz.speed_factor(self.cell)
            if hz.pfa(self.cell[0]) >= DCH_TRIGGER_G:
                debris *= RUN_IN_SHAKING_SPEED       # staggering in the shaking
        return (base * smoke_factor * crowd_factor * stair_factor * injury_factor
                * crawl_factor * counter * dark * debris)

    def _maybe_fall(self, dt, environment, crowd):
        """Running in a crowd or on stairs carries a small risk of falling."""
        on_stairs = self.cell in getattr(environment, "stair_flights", ())
        at_risk = self.panic >= RUN_PANIC_THRESHOLD and (on_stairs or crowd >= 3)
        if not at_risk or self.fell:
            return
        if self.rng.random() < FALL_RATE * self.panic * dt:
            self.fell = True
            if not self.injured:
                self.injured = True
                self.injury_time = self.time
            if self.rng.random() < FALL_SERIOUS_PROBABILITY and self.on_level_cell():
                self._become_incapacitated("fall")

    @staticmethod
    def _cell_danger(cell, hazard, fire):
        """Local danger score: smoke cost plus nearby burning cells."""
        if cell in fire:
            return math.inf
        floor, x, y = cell
        burning_neighbours = sum(
            1 for n in ((floor, x + 1, y), (floor, x - 1, y),
                        (floor, x, y + 1), (floor, x, y - 1))
            if n in fire
        )
        return hazard.cost_at(cell) + 25.0 * burning_neighbours

    def _shelter_target(self, environment, hazard, current, taken=()):
        """Safest reachable cell on this floor for sheltering in place."""
        fire = getattr(hazard, "fire", set())
        f = current[0]
        fire_here = [c for c in fire if c[0] == f]
        seen = {current: 0}
        queue = [current]
        i = 0
        while i < len(queue) and len(seen) < SHELTER_SEARCH_CELLS:
            cell = queue[i]
            i += 1
            for n in environment.neighbors(cell):
                if n in seen or n[0] != f or n in fire or n in environment.stair_flights:
                    continue
                seen[n] = seen[cell] + 1
                queue.append(n)
        best, best_score = None, None
        W, H = environment.width, environment.height
        for cell, dist in seen.items():
            room = environment.room_at(cell)
            if room is not None and "stair" in room.lower():
                continue
            fd = min((abs(c[1] - cell[1]) + abs(c[2] - cell[2]) for c in fire_here), default=30)
            window = min(cell[1], W - 1 - cell[1], cell[2], H - 1 - cell[2]) <= 1
            if cell in taken:
                continue
            score = (20.0 * min(1.0, hazard.smoke_at(cell)) + 3.0 * max(0, 8 - fd)
                     + 0.05 * dist + (0.0 if room is not None else 4.0)
                     + (0.0 if window else 1.5))
            if best_score is None or score < best_score:
                best, best_score = cell, score
        return best

    def _update_shelter(self, environment, hazard, current, on_floor_cell, other_agents=()):
        """Trapped with no way out: go to a shelter, close the door, call for help."""
        fire = getattr(hazard, "fire", set())
        if self.shelter_cell is not None and any(
                c[0] == self.shelter_cell[0]
                and abs(c[1] - self.shelter_cell[1]) + abs(c[2] - self.shelter_cell[2]) <= SHELTER_FIRE_LIMIT
                for c in fire):
            self.shelter_cell = None           # fire reached the shelter: move on
            self.sheltering = False
        if self.shelter_cell is None and on_floor_cell:
            taken = {o.shelter_cell for o in other_agents
                     if o is not self and o.shelter_cell is not None}
            self.shelter_cell = self._shelter_target(environment, hazard, current, taken)
        if self.shelter_cell is None:
            return False
        if current == self.shelter_cell:
            self.sheltering = True
            self.path = []
            self.state = "Sheltering"
            self._close_doors(environment, hazard, current)
            return True
        if on_floor_cell:
            self.path = astar(current, [self.shelter_cell], environment,
                              self._route_cost_function(hazard))
            if not self.path:
                self.shelter_cell = None
                return False
        self.state = "Moving to shelter"
        return False

    def _close_doors(self, environment, hazard, current):
        """Close the doors of the room this person shelters in."""
        if not hasattr(hazard, "close_door"):
            return
        room = environment.room_at(current)
        box = environment.rooms.get((current[0], room)) if room else None
        if box is None:
            return
        x0, y0, x1, y1 = box
        for door in getattr(environment, "doors", ()):
            f, x, y = door
            if f == current[0] and x0 - 1 <= x <= x1 + 1 and y0 - 1 <= y <= y1 + 1:
                hazard.close_door(door)

    def _refuge_step(self, environment, hazard, current):
        fire = getattr(hazard, "fire", set())
        here = self._cell_danger(current, hazard, fire)
        options = [c for c in environment.neighbors(current) if c[0] == current[0]]
        if not options:
            return None
        best = min(options, key=lambda c: self._cell_danger(c, hazard, fire))
        if self._cell_danger(best, hazard, fire) < here - 1e-6:
            return best
        return None

    # =================================================================
    # EARTHQUAKE
    # =================================================================
    def struck(self, hurt, kind, heavy=False, trapped=False):
        """Hit by a falling object (called by the engine). trapped = caught
        under it (cannot get out alone), whether or not badly hurt."""
        if trapped and hurt != "fatal" and not self.casualty:
            self.pinned = True
            self.was_pinned = True
            self.pinned_time = self.time
            self.covering = False
            if not self.incapacitated:
                self._become_incapacitated("struck")
                self.state = "Trapped under debris"
        if hurt is None:
            return
        level = {"minor": 1, "serious": 2, "fatal": 3}[hurt]
        self.trauma = max(self.trauma, level)
        if not self.injured:
            self.injured = True
            self.injury_time = self.time
        if level >= 2 and not self.incapacitated:
            self._become_incapacitated("struck")
            self.covering = False
        if level >= 2 and heavy and not self.pinned:
            self.pinned = True
            self.was_pinned = True
            self.pinned_time = self.time
        if level >= 3:
            self.casualty = True
            self.casualty_time = self.time
            self.status = "casualty"
            self.state = "Casualty"
            self.path = []
            self.awaiting_rescue = False
            self.escorted_by = None
            self.pinned = False

    def freed(self):
        """Rescuers lifted the debris off. Someone not badly hurt can walk
        out with a rescuer; the seriously injured are carried."""
        self.pinned = False
        if self.trauma < 2 and self.incapacitated and self.immobile_cause == "struck" \
                and not self.casualty:
            self.incapacitated = False
            self.immobile_cause = None
            self.status = "trapped"
            self.state = "Freed - walking out with a rescuer"
            self.path = []
            self.replan_timer = 0.0
            return True
        return False

    @property
    def protection(self):
        """Share of the falling-object risk removed right now (0 until the
        person is actually down and under cover)."""
        if self.covering and self.cover_timer >= DCH_DROP_TIME:
            return self.cover_protection
        return 0.0

    def _find_cover(self, environment):
        f, x, y = self.cell
        if self.cell in getattr(environment, "stair_flights", ()) or \
                self.cell in getattr(environment, "landings", ()):
            return "stairs", COVER_ON_STAIRS
        furniture = getattr(environment, "furniture", {})
        for n in ((f, x + 1, y), (f, x - 1, y), (f, x, y + 1), (f, x, y - 1),
                  (f, x + 1, y + 1), (f, x - 1, y - 1), (f, x + 1, y - 1), (f, x - 1, y + 1)):
            if furniture.get(n) in COVER_FURNITURE:
                return "table", COVER_UNDER_TABLE
        return "wall", COVER_AGAINST_WALL

    def _quake_step(self, dt, environment, hazard):
        """Drop, cover and hold while it shakes. Returns True if the person
        does nothing else this step."""
        busy = self._quake_busy(dt, environment, hazard)
        # The reaction clock keeps running while people take cover (their
        # start time is measured from the beginning of the run).
        if busy and self.status == "pre_evacuation":
            self.reaction_elapsed += dt
        return busy

    def _quake_busy(self, dt, environment, hazard):
        pfa = hazard.pfa(self.cell[0])
        alarm = getattr(hazard, "quake_alarm", False)
        if (pfa >= DCH_TRIGGER_G or alarm) and not self.evacuated and self.escorted_by is None:
            self.stand_up_timer = self.rng.uniform(*QUAKE_REACTION)
            # A moment to realise what is happening (not if already under
            # cover); quicker when the earthquake alarm is sounding.
            if self.recognise_left is None:
                median, cap = ((ALARM_RECOGNISE_MEDIAN, ALARM_RECOGNISE_MAX) if alarm
                               else (RECOGNISE_MEDIAN, RECOGNISE_MAX))
                self.recognise_left = 0.0 if self.covering else min(
                    cap, self.rng.lognormvariate(math.log(median), RECOGNISE_SIGMA))
            if self.recognise_left > 0:
                self.recognise_left -= dt
                self._shake_fall_risk(dt, pfa)
                if self.incapacitated:
                    return True
                self.state = "Startled"
                if self.status == "pre_evacuation" or self.dch:
                    return True                 # stops, looks around
                return False                    # was already walking: keeps going
            if self.dch and not self.mobility_impaired:
                if not self.covering:
                    self.covering = True
                    self.cover_timer = 0.0
                    self.cover_kind, self.cover_protection = self._find_cover(environment)
                self.cover_timer += dt
                self.cover_time += dt
                self.state = {"table": "Drop, cover, hold (under desk)",
                              "wall": "Drop, cover, hold (by a wall)",
                              "stairs": "Crouching, holding the rail"}[self.cover_kind]
                return True
            if self.mobility_impaired:
                # Wheelchair users: lock the wheels, cover head and neck.
                if not self.covering:
                    self.covering = True
                    self.cover_timer = 0.0
                    self.cover_kind, self.cover_protection = "wall", COVER_AGAINST_WALL
                self.cover_timer += dt
                self.state = "Lock wheels, cover head"
                return True
            # Did not drop: on their feet in the shaking - may fall.
            self._shake_fall_risk(dt, pfa)
            if self.incapacitated:
                return True
            if self.freeze_type == "freeze":
                self.state = "Frozen in place"
                return True
            if self.status == "pre_evacuation" and not self.cue_received:
                # Tries to get out while it still shakes.
                self.cue_received = True
                self.reaction_delay = min(self.reaction_delay,
                                          self.reaction_elapsed + self.rng.uniform(0.5, 2.0))
            self.label, self.label_timer = "Running in the shaking", 1.0
            return False
        if pfa < DCH_TRIGGER_G and not alarm:
            self.recognise_left = None          # the next shock needs recognising again
        if self.covering:
            # Shaking over: get up after a moment.
            self.stand_up_timer -= dt
            if self.stand_up_timer > 0:
                return True
            self.covering = False
            self.cover_protection = 0.0
            # Keep the route: someone crouching on a stair flight cannot
            # plan a new one there (routes start on level ground).
        return False

    def _help_trapped(self, dt, environment, hazard, other_agents, occupancy):
        """After the shaking: go and help a colleague trapped under debris.
        Returns True while busy helping."""
        from hazards.earthquake import (CIVILIAN_FREE_TIME, PIN_TOO_HEAVY, CIVILIAN_GIVE_UP,
                                        HELP_SHARE, HELP_RADIUS, MAX_HELPERS, FIRST_AID_TIME,
                                        TOOL_FREE_TIME, TOOL_FAILS, TOOL_GIVE_UP)
        if (hazard.elapsed < hazard.shake_end or self.mobility_impaired or self.trauma >= 2
                or self.incapacitated or self.covering
                or self.carried_by is not None or self.escorted_by is not None
                or self.status not in ("evacuating", "trapped", "pre_evacuation")
                or self.chair_victim is not None):
            self._stop_helping()
            return False
        v = self.helping
        # Too dangerous (fire / smoke close): leave them for the rescuers.
        if self.local_smoke >= WARDEN_ABORT_SMOKE:
            if v is not None:
                v.reported = True
            self._stop_helping()
            return False
        if v is None:
            self.help_scan -= dt
            if self.help_scan > 0:
                return False
            self.help_scan = 2.0
            f, x, y = self.cell
            near = [a for a in other_agents
                    if a is not self and a.pinned and not a.casualty and not a.free_given_up
                    and a.cell[0] == f and abs(a.cell[1] - x) + abs(a.cell[2] - y) <= HELP_RADIUS
                    and len(a.helpers) < MAX_HELPERS and a.carried_by is None]
            if not near:
                return False
            if self.will_help is None:
                self.will_help = self.warden or self.rng.random() < HELP_SHARE
            if not self.will_help:
                return False
            v = min(near, key=lambda a: abs(a.cell[1] - x) + abs(a.cell[2] - y))
            route = astar(self.cell, [v.cell], environment, self._route_cost_function(hazard))
            if not route and abs(v.cell[1] - x) + abs(v.cell[2] - y) > 1:
                return False
            self.helping = v
            v.helpers.add(self.id)
            self.path = route
            self.help_timer = 0.0
            self.sheltering = False
            if self.status == "pre_evacuation":
                # Seeing a colleague trapped is a cue on its own: act now.
                self.status = "evacuating"
                self.cue_received = True
                self.reaction_delay = min(self.reaction_delay, self.reaction_elapsed)
            self._show("Going to help", 3.0)
        # The victim no longer needs us?
        if v.casualty or v.carried_by is not None or v.escorted_by is not None or \
                (not v.pinned and self.help_timer <= 0):
            self._stop_helping()
            return False
        current = self.cell
        close = v.cell[0] == current[0] and \
            abs(v.cell[1] - current[1]) + abs(v.cell[2] - current[2]) <= 1
        if not close:
            self.state = "Going to help a trapped colleague"
            if (not self.path or self.replan_timer <= 0) and self.on_level_cell():
                self.path = astar(current, [v.cell], environment, self._route_cost_function(hazard))
                self.replan_timer = REPLAN_INTERVAL
                if not self.path:
                    self._stop_helping()
                    return False
            self.replan_timer -= dt
            self.speed = self._effective_speed(environment, 0.0)
            self.advance(dt, environment, self.speed, occupancy, other_agents, [v.cell])
            return True
        # Badly hurt colleague already freed: first aid, then go for help.
        if not v.pinned:
            self.help_timer -= dt
            self.state = "First aid for an injured colleague"
            if self.help_timer <= 0:
                v.reported = True
                self._stop_helping()
                self._show("Going for help", 4.0)
                self.path = []
                return False
            return True
        # Lifting the debris off.
        if v.free_task is None:
            r = hazard.qrng
            v.free_task = [r.uniform(*CIVILIAN_FREE_TIME), r.random() >= PIN_TOO_HEAVY, 0.0, 1]
        v.free_task[2] += dt
        self.state = "Freeing a trapped colleague"
        if v.free_given_up:                  # the other helper already gave up
            self._stop_helping()
            self.path = []
            return False
        if not v.free_task[1] and v.free_task[3] == 1 and v.free_task[2] >= CIVILIAN_GIVE_UP:
            # Too heavy to lift: lever it off with a desk leg / chair.
            r = hazard.qrng
            v.free_task[:] = [r.uniform(*TOOL_FREE_TIME), r.random() >= TOOL_FAILS, 0.0, 2]
            hazard.quake_events.append(f"Occupants lever the debris off occupant {v.id} with a "
                                       "desk leg")
            return True
        if not v.free_task[1] and v.free_task[3] == 2 and v.free_task[2] >= TOOL_GIVE_UP:
            v.free_given_up = True
            v.reported = True
            hazard.quake_events.append(f"Occupants could not lift the debris off occupant {v.id} "
                                       "- they report where they are to the rescuers")
            self._stop_helping()
            self.path = []
            self._show("Too heavy - going for help", 4.0)
            return False
        if v.free_task[1] and v.free_task[2] >= v.free_task[0]:
            walks = v.freed()
            v.freed_by_occupants = True
            self.helped_free += 1
            hazard.quake_events.append(
                f"Occupants freed occupant {v.id} from under the debris"
                + (" - they walk out together" if walks else
                   " - badly hurt, not moved; first aid until help is called"))
            if walks:
                v.status = "evacuating"         # leaves with the others
                v.state = "Freed - leaving"
                self._stop_helping()
                self.path = []
                return False
            self.help_timer = FIRST_AID_TIME
            return True
        return True

    def _stop_helping(self):
        if self.helping is not None:
            self.helping.helpers.discard(self.id)
        self.helping = None

    def _shake_fall_risk(self, dt, pfa):
        """On their feet in strong shaking: may fall (once)."""
        excess = max(0.0, pfa - STAND_LIMIT_G)
        if self.shake_fall or self.rng.random() >= SHAKE_FALL_RATE * excess * dt:
            return
        self.shake_fall = True
        self.fell = True
        u = self.rng.random()
        if u < SHAKE_FALL_INJURY and not self.injured:
            self.injured = True
            self.injury_time = self.time
            self.trauma = max(self.trauma, 1)
        if u < SHAKE_FALL_SERIOUS:
            self._become_incapacitated("fall")

    def mark_evacuated(self, exit_cell, rescued=False):
        self.evacuated = True
        self.status = "evacuated"
        self.state = "Safe"
        self.cell = exit_cell
        self.position = [float(exit_cell[0]), float(exit_cell[1]), float(exit_cell[2])]
        self.evacuation_time = self.time
        self.exit_used = exit_cell
        self.path = []
        self.awaiting_rescue = False
        self.carried_by = None
        self.escorted_by = None
        if rescued:
            self.rescued = True
            self.rescue_time = self.time

    # =================================================================
    # LIFTS AND FIRE WARDENS
    # =================================================================

    def make_unaware(self, rng):
        """This person notices nothing for a while (see UNAWARE_TIME)."""
        self.unaware_until = self.alarm_delay + rng.uniform(*UNAWARE_TIME)
        self.reaction_delay = max(self.reaction_delay, self.unaware_until)
        self.elevator_user = False

    def make_visitor(self):
        """A visitor: knows only the main (west) entrance they came in by."""
        self.visitor = True
        self.knows_building = False
        self.elevator_user = False

    def _visitor_route(self, environment, cost, path):
        """A visitor heads for the entrance they know, unless the exit on
        the chosen route can actually be seen from here (lit sign within
        visibility and close by) or a warden told them the way."""
        if self.knows_building or not path:
            return path
        if exit_group(path[-1]) == VISITOR_ENTRANCE:
            return path
        end = path[-1]
        seen = (end[0] == self.cell[0] and len(path) <= VISITOR_SIGHT_CELLS
                and self.visibility * 2 >= len(path))
        if seen:
            return path
        known = astar(self.cell, self._exit_goals(environment, VISITOR_ENTRANCE), environment, cost)
        return known or path

    def make_warden(self, sweep_cells, rng):
        """Turn this occupant into the fire warden of their floor."""
        self.warden = True
        self.elevator_user = False
        self.mobility_impaired = False
        self.reaction_delay = self.alarm_delay + rng.uniform(*WARDEN_REACTION)
        self.stress = 0.05
        self.panic = 0.05
        self.panic_sensitivity *= 0.5
        self.herding = 0.0
        self.hesitancy = 0.0
        self.sweep = list(sweep_cells)

    def board_lift(self, car):
        self.in_lift = car
        self.elevator_phase = "riding"
        self.path = []
        self.state = "In lift"

    def leave_lift(self, cell):
        """Step out of the lift on the floor where the car stopped."""
        self.in_lift = None
        self.rode_lift = True
        self.elevator_phase = "done"
        if cell is not None:
            self.cell = cell
            self.position = [float(cell[0]), float(cell[1]), float(cell[2])]
        self.path = []
        self.status = "evacuating"
        self._show("Out of the lift", 2.0)

    def _lift_lobby(self, environment):
        for lift in getattr(environment, "elevators", ()):
            if lift["floor"] == self.cell[0]:
                return lift
        return None

    def _give_up_lift(self, environment, hazard, other_agents, reason):
        self.elevator_phase = "done"
        self.path = []
        self.panic = min(1.0, self.panic + 0.08)
        self._choose_exit(environment, hazard, other_agents)
        self._show("Taking stairs", 3.0)
        self.state = "Taking stairs"

    def _update_lift(self, dt, environment, hazard, other_agents, occupancy, crowd,
                     current):
        """Returns True when the person is done with the lifts."""
        lift = self._lift_lobby(environment)
        if lift is None:
            self.elevator_phase = "done"
            return True
        system = getattr(environment, "lift_system", None)
        in_service = system is not None and system.in_service
        # While the lifts still run normally a little smoke does not stop
        # someone waiting for one; once they are recalled any cue does.
        smoke_limit = LIFT_SMOKE_GIVE_UP if in_service else CUE_SMOKE_LEVEL
        if (self.elevator_told or self.local_smoke >= smoke_limit
                or self.fire_nearby):
            self._give_up_lift(environment, hazard, other_agents, "cue")
            return True
        near = min(abs(current[1] - c[1]) + abs(current[2] - c[2]) for c in lift["lobby"])
        same_side = environment.room_at(current) == environment.room_at(lift["lobby"][0])
        if self.elevator_phase == "waiting" or (near <= ELEVATOR_NEAR - 1 and same_side
                                                 and self.on_level_cell()):
            self.elevator_phase = "waiting"
            if not in_service:
                self.elevator_wait += dt      # only counts once nothing comes
            self.used_elevator_time += dt
            self.state = "Waiting for lift"
            self.path = []
            if self.elevator_wait >= self.elevator_patience:
                self._give_up_lift(environment, hazard, other_agents, "patience")
                return True
            return False
        # Walking to the lifts.
        if (not self.path or self.replan_timer <= 0) and self.on_level_cell():
            self.path = astar(current, lift["lobby"], environment,
                              self._route_cost_function(hazard))
            self.replan_timer = REPLAN_INTERVAL
            if not self.path:
                self._give_up_lift(environment, hazard, other_agents, "no route")
                return True
        self.replan_timer -= dt
        self.speed = self._effective_speed(environment, crowd)
        result = self.advance(dt, environment, self.speed, occupancy, other_agents,
                              lift["lobby"])
        if result == "goal":
            self.elevator_phase = "waiting"
        self.state = "Congested" if result == "blocked" else "To the lift"
        return False

    def _warn_people(self, other_agents):
        f = self.cell[0]
        for other in other_agents:
            if other is self or other.evacuated or other.casualty or other.cell[0] != f:
                continue
            d = math.hypot(other.position[1] - self.position[1],
                           other.position[2] - self.position[2])
            if d > WARDEN_VOICE_RADIUS:
                continue
            if not other.knows_building:
                other.knows_building = True       # the warden shows them the nearest way out
                other.path = []
            if other.status == "pre_evacuation" and not other.warned:
                other.warned = True
                other.cue_received = True
                other.reaction_delay = min(
                    other.reaction_delay,
                    other.reaction_elapsed + self.rng.uniform(*WARNED_RESPONSE))
                self.people_warned += 1
            if other.elevator_phase in ("going", "waiting") and not other.elevator_told:
                other.elevator_told = True
                other.warned = True
                self.people_warned += 1

    def _update_sweep(self, dt, environment, hazard, other_agents, occupancy, crowd,
                      current):
        """Returns True when the warden has finished (or abandoned) the sweep."""
        fire = getattr(hazard, "fire", set())
        close_fire = any(c[0] == current[0] and abs(c[1] - current[1]) + abs(c[2] - current[2]) <= 2
                         for c in fire)
        if self.local_smoke >= WARDEN_ABORT_SMOKE or close_fire:
            self.warden_phase = "done"
            self.path = []
            self._choose_exit(environment, hazard, other_agents)
            self._show("Leaving", 2.0)
            return True
        self._warn_people(other_agents)
        while self.sweep and abs(self.sweep[0][1] - current[1]) + abs(self.sweep[0][2] - current[2]) <= 1:
            self.sweep.pop(0)
            self.path = []
        if not self.sweep:
            self.warden_phase = "done"
            self.path = []
            self._choose_exit(environment, hazard, other_agents)
            self._show("Floor clear", 3.0)
            return True
        target = self.sweep[0]
        if (not self.path or self.replan_timer <= 0) and self.on_level_cell():
            self.path = astar(current, [target], environment, self._route_cost_function(hazard))
            self.replan_timer = REPLAN_INTERVAL
            if not self.path:
                self.sweep.pop(0)
                return False
        self.replan_timer -= dt
        self.speed = self._effective_speed(environment, crowd)
        result = self.advance(dt, environment, self.speed, occupancy, other_agents, [target])
        if result == "goal":
            self.path = []
        self.state = "Congested" if result == "blocked" else "Sweeping"
        return False

    # =================================================================
    # GROUPS AND THE EVACUATION CHAIR
    # =================================================================

    def _group_active(self):
        """Other members still inside and able to move on their own."""
        if not self.group or self.left_group:
            return []
        return [m for m in self.group
                if m is not self and not m.evacuated and not m.casualty
                and not m.incapacitated and m.carried_by is None
                and not m.awaiting_rescue and m.in_lift is None
                and not m.left_group and m.status in ("evacuating", "pre_evacuation")]

    def _group_leader(self):
        """The member who decides the exit (lowest id still with the group)."""
        active = self._group_active()
        if not active:
            return None
        leader = min(active + [self], key=lambda m: m.id)
        return None if leader is self else leader

    def _remaining(self):
        return len(self.path) if self.path else 0

    def _group_wait(self, dt, environment, current, on_floor_cell):
        """True while this member waits for the others to catch up."""
        self.waiting_for_group = False
        if not self.group or self.left_group or self.escorted_by is not None:
            return False
        if self.status != "evacuating" or not on_floor_cell:
            return False
        if current in getattr(environment, "stair_flights", ()):
            return False
        active = self._group_active()
        if not active:
            return False
        if self.local_smoke >= GROUP_SMOKE_LEAVE or self.fire_nearby:
            self.left_group = True
            self._show("Going on alone", 3.0)
            return False
        mine = self._remaining()
        behind = False
        for m in active:
            if m.cell[0] > current[0]:
                behind = True                 # still on a floor above
            elif m.cell[0] == current[0]:
                gap = abs(m.cell[1] - current[1]) + abs(m.cell[2] - current[2])
                if gap > GROUP_GAP and (m.status == "pre_evacuation" or m._remaining() > mine):
                    behind = True
        if not behind:
            return False
        self.group_wait += dt
        if self.group_wait >= GROUP_MAX_WAIT:
            self.left_group = True
            self._show("Going on alone", 3.0)
            return False
        self.waiting_for_group = True
        return True

    def _group_speed(self, speed):
        """Walk no faster than the slowest member close by."""
        if not self.group or self.left_group:
            return speed
        f, x, y = self.cell
        near = [m.speed for m in self._group_active()
                if m.status == "evacuating" and m.cell[0] == f
                and abs(m.cell[1] - x) + abs(m.cell[2] - y) <= GROUP_GAP and m.speed > 0]
        return min([speed] + [v * 1.05 for v in near])

    def _lost_step(self, environment, fire, current, other_agents):
        """Next step when the exit signs can't be seen: follow someone who is
        heading out and can be seen, otherwise feel along the walls."""
        f, x, y = current
        sight = max(1.0, self.visibility / 0.5)          # cells
        leaders = [a for a in other_agents
                   if a is not self and a.status == "evacuating" and not a.evacuated
                   and not a.casualty and a.disoriented_timer <= 0.0 and a.path
                   and a.cell[0] == f and 0 < abs(a.cell[1] - x) + abs(a.cell[2] - y) <= min(sight, 6)]
        options = [c for c in environment.neighbors(current) if c not in fire and c[0] == f]
        if not options:
            return None
        if leaders:
            lead = min(leaders, key=lambda a: abs(a.cell[1] - x) + abs(a.cell[2] - y))
            self.following = lead
            return min(options, key=lambda c: abs(c[1] - lead.cell[1]) + abs(c[2] - lead.cell[2]))
        self.following = None
        walls = environment.walls
        # Prefer cells along a wall, and keep going the same way.
        last = getattr(self, "_last_cell", None)

        def score(c):
            along = sum(1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        if (c[0], c[1] + dx, c[2] + dy) in walls)
            back = 1 if last is not None and c == last else 0
            return (-(along > 0), back, self.rng.random())
        self._last_cell = current
        return min(options, key=score)

    def _release_chair(self):
        v = self.chair_victim
        if v is not None and v.chair_helper is self:
            v.chair_helper = None
        self.chair_victim = None

    def _update_chair(self, dt, environment, hazard, other_agents, occupancy, crowd, current):
        """Warden with an evacuation chair. True while busy with it."""
        if self.warden_phase == "sweeping":
            return False
        fire = getattr(hazard, "fire", set())
        danger = self.local_smoke >= WARDEN_ABORT_SMOKE or any(
            c[0] == current[0] and abs(c[1] - current[1]) + abs(c[2] - current[2]) <= 2
            for c in fire)
        v = self.chair_victim

        # ---- Taking someone down in the chair ----
        if v is not None and v.carried_by is self and v.casualty:
            v.carried_by = None             # died on the way: left for the firefighters
            v.in_chair = False
            self._release_chair()
            self.chair_done = True
            self.path = []
            return False
        if v is not None and v.carried_by is self:
            exits = [normalize_cell(e) for e in environment.exits]
            if (not self.path or self.replan_timer <= 0) and self.on_level_cell():
                self.path = astar(current, exits, environment, self._route_cost_function(hazard))
                self.replan_timer = REPLAN_INTERVAL
            self.replan_timer -= dt
            on_stairs = current in getattr(environment, "stair_flights", ())
            speed = EVAC_CHAIR_STAIR_SPEED if on_stairs else EVAC_CHAIR_LEVEL_SPEED
            speed *= max(MIN_SMOKE_SPEED_FACTOR, 1.0 - (1.0 - MIN_SMOKE_SPEED_FACTOR) * self.local_smoke)
            if getattr(environment, "power_out", False):
                speed *= DARK_SPEED_FACTOR
            self.speed = speed
            result = self.advance(dt, environment, speed, occupancy, other_agents, exits) \
                if self.path else None
            v.cell = self.cell
            v.position = list(self.position)
            self.state = "Evacuation chair"
            if result == "goal" or self.cell in exits:
                v.carried_by = None
                v.in_chair = False
                v.chair_helper = None
                v.assisted_out = True
                v.mark_evacuated(self.cell)
                self.people_assisted += 1
                self.chair_victim = None
                self.chair_done = True
                self.mark_evacuated(self.cell)
            return True

        # ---- Going to a wheelchair user at a stair landing ----
        if v is not None:
            if (v.casualty or v.evacuated or v.carried_by is not None
                    or v.escorted_by is not None or not v.awaiting_rescue or danger):
                self._release_chair()
                if danger:
                    self.chair_done = True
                return False
            if v.cell[0] == current[0] and self.on_level_cell() and \
                    abs(v.cell[1] - current[1]) + abs(v.cell[2] - current[2]) <= 1:
                v.carried_by = self
                v.in_chair = True
                v.awaiting_rescue = False
                v.status = "evacuating"
                v.cell = self.cell
                v.position = list(self.position)
                self.path = []
                self._show("Evacuation chair", 3.0)
                return True
            if (not self.path or self.replan_timer <= 0) and self.on_level_cell():
                self.path = astar(current, [v.cell], environment, self._route_cost_function(hazard))
                self.replan_timer = REPLAN_INTERVAL
                if not self.path:
                    self._release_chair()
                    self.chair_done = True
                    return False
            self.replan_timer -= dt
            self.speed = self._effective_speed(environment, crowd)
            self.advance(dt, environment, self.speed, occupancy, other_agents, [v.cell])
            self.state = "Fetching evacuation chair"
            return True

        # ---- Anyone on this floor waiting at a landing? ----
        if danger or current[0] == 0:
            self.chair_done = danger or self.chair_done
            return False
        waiting = [a for a in other_agents
                   if a.awaiting_rescue and a.mobility_impaired and a.carried_by is None
                   and a.escorted_by is None and not a.casualty and a.chair_helper is None
                   and a.cell[0] == current[0]]
        if not waiting:
            return False
        v = min(waiting, key=lambda a: abs(a.cell[1] - current[1]) + abs(a.cell[2] - current[2]))
        self.chair_victim = v
        v.chair_helper = self
        self.path = []
        self.replan_timer = 0.0
        self._show("Getting evacuation chair", 3.0)
        return True

    # =================================================================
    # MAIN UPDATE
    # =================================================================

    def update(self, dt, environment, hazard, other_agents, occupancy=None):

        if self.evacuated or self.casualty:
            return

        self.time += dt

        # ---- Perception and health (apply to everyone inside) -------
        self.perception_timer -= dt
        if self.in_lift is not None:
            # In a car: smoke from the shaft at the nearest floor's lobby,
            # much reduced (closed car), more if the car is stuck.
            car = self.in_lift
            system = getattr(environment, "lift_system", None)
            lobby = system.lobby(int(round(car.pos))) if system else []
            smoke = max((hazard.smoke_at(c) for c in lobby), default=0.0)
            self.local_smoke = smoke * (LIFT_DOSE_FACTOR * (2.0 if car.stuck else 1.0))
            self.fire_here = False
            self.fire_nearby = False
        elif self.perception_timer <= 0.0:
            self.perception_timer = PERCEPTION_INTERVAL
            self._perceive(hazard)

        self.crawling = (self.local_smoke >= CRAWL_SMOKE_LEVEL
                         and self.status != "pre_evacuation"
                         and self.carried_by is None and self.escorted_by is None
                         and not self.incapacitated and not self.awaiting_rescue)
        self._accumulate_dose(dt)
        self._update_health()
        if self.incapacitated or self.casualty:
            self.crawling = False

        if self.casualty:
            return
        if self.carried_by is not None:
            carrier = self.carried_by
            if getattr(carrier, "incapacitated", False) or getattr(carrier, "casualty", False):
                # The warden with the chair collapsed: wait for the firefighters.
                carrier.chair_victim = None
                self.carried_by = None
                self.in_chair = False
                self.chair_helper = None
                self.awaiting_rescue = True
                self.status = "awaiting_rescue"
                self.state = "Awaiting rescue"
                return
            self.state = "In evacuation chair" if self.in_chair else "Being carried"
            return
        if self.incapacitated:
            return

        # ---- Earthquake: drop, cover and hold while it shakes ----------
        self._speed_hazard = hazard
        if hasattr(hazard, "pfa") and self.in_lift is None:
            if self._quake_step(dt, environment, hazard):
                return
            if self._help_trapped(dt, environment, hazard, other_agents, occupancy):
                return

        # ---- Riding in a lift car ------------------------------------
        if self.in_lift is not None:
            self.state = "Stuck in lift" if self.in_lift.stuck else "In lift"
            return

        # ---- Pre-movement -------------------------------------------
        if self.status == "pre_evacuation":
            self.reaction_elapsed += dt

            unaware = self.reaction_elapsed < self.unaware_until
            smoke_cue = UNAWARE_SMOKE_LEVEL if unaware else CUE_SMOKE_LEVEL
            group_cue = bool(self.group) and any(
                m.cue_received and not m.casualty for m in self.group if m is not self)
            if not self.cue_received and (
                self.local_smoke >= smoke_cue or self.fire_nearby or group_cue
            ):
                self.cue_received = True
                self.reaction_delay = min(
                    self.reaction_delay,
                    self.reaction_elapsed + self.rng.uniform(*CUE_RESPONSE_TIME)
                )

            if self.reaction_elapsed < self.reaction_delay:
                self.state = "Waiting"
                return

            self.status = "evacuating"
            self.start_time = self.time
            if self.warden and self.sweep:
                self.warden_phase = "sweeping"
                self.path = []
            elif (self.elevator_user and self.cell[0] > 0 and not self.warned
                  and self._lift_lobby(environment) is not None):
                self.elevator_phase = "going"
                self.path = []
            else:
                self._choose_exit(environment, hazard, other_agents)

        current = self.logical_cell()
        self.cell = current
        goals_all = [normalize_cell(e) for e in environment.exits]

        if current in goals_all:
            self.mark_evacuated(current, rescued=self.escorted_by is not None)
            return

        crowd = self._crowd_count(other_agents)
        self._update_panic(dt, crowd)
        self.label_timer = max(0.0, self.label_timer - dt)
        on_floor_cell = self.on_level_cell()

        # ---- Lifts (out of service) and the warden's sweep -------------
        if self.escorted_by is not None:
            if self.elevator_phase in ("going", "waiting"):
                self.elevator_phase = "done"
            if self.warden_phase == "sweeping":
                self.warden_phase = "done"
        if self.elevator_phase in ("going", "waiting"):
            if not self._update_lift(dt, environment, hazard, other_agents, occupancy,
                                     crowd, current):
                return
        if self.warden_phase == "sweeping":
            if not self._update_sweep(dt, environment, hazard, other_agents, occupancy,
                                      crowd, current):
                return
        if self.warden and not self.chair_done and self.escorted_by is None:
            if self._update_chair(dt, environment, hazard, other_agents, occupancy,
                                  crowd, current):
                return

        # ---- Sheltering in place behind a closed door --------------------
        if self.sheltering:
            fire = getattr(hazard, "fire", set())
            fire_close = self.shelter_cell is not None and any(
                c[0] == current[0] and abs(c[1] - current[1]) + abs(c[2] - current[2]) <= SHELTER_FIRE_LIMIT
                for c in fire)
            if self.escorted_by is not None or fire_close:
                self.sheltering = False            # leaving with a firefighter / fire too close
                if fire_close:
                    self.shelter_cell = None
            else:
                # Stay put; every few seconds check whether the way out is clear
                # again (e.g. after the firefighters knocked the fire down).
                self.replan_timer -= dt
                if self.replan_timer <= 0 and on_floor_cell:
                    self.replan_timer = REPLAN_INTERVAL * 3
                    self._replan(environment, hazard)
                    # Earthquake: a route means the jammed door was forced or
                    # the debris cleared - they leave on their own.
                    quake_clear = bool(self.path) and hasattr(hazard, "obstruction")
                    if self.path and (self.status == "evacuating" or quake_clear):
                        self.sheltering = False
                        self.shelter_cell = None
                        self.status = "evacuating"
                        self._show("Way out clear", 3.0)
                    else:
                        self.path = []
                if self.sheltering:
                    self.status = "trapped"
                    self.state = "Sheltering"
                    return

        # ---- Waiting at a refuge for assisted rescue -----------------
        if self.awaiting_rescue:
            if self.escorted_by is None:
                self.status = "awaiting_rescue"
                self.state = "Awaiting rescue"
                return
            self.awaiting_rescue = False

        # ---- Hesitation (stops briefly, only on a level cell) --------
        if self.escorted_by is None:
            if self.hesitation_timer > 0.0:
                self.hesitation_timer -= dt
                self.state = "Hesitating"
                return

            if (
                on_floor_cell
                and current not in getattr(environment, "stair_flights", ())
                and self.rng.random() < self.hesitancy * (1.0 - self.panic) * dt
            ):
                self.hesitation_timer = self.rng.uniform(*HESITATION_DURATION)
                self.state = "Hesitating"
                return

        # ---- Disorientation in smoke ---------------------------------
        if self.disoriented_timer > 0.0:
            self.disoriented_timer -= dt
            if self.disoriented_timer <= 0.0:
                self.path = []           # forces a fresh route
        elif (
            on_floor_cell
            and self.escorted_by is None
            and self.visibility < SIGNS_VISIBLE_M
            and self.rng.random() < (
                LOST_RATE * (1.0 - self.visibility / SIGNS_VISIBLE_M)
                * (0.5 + self.panic) * dt
                * (DARK_DISORIENTATION_FACTOR if getattr(environment, "power_out", False) else 1.0)
            )
        ):
            # Can't see the exit signs any more: lost for a few seconds.
            self.disoriented_timer = self.rng.uniform(*DISORIENTATION_DURATION)
            self.path = []
            self.following = None

        disoriented = self.disoriented_timer > 0.0
        fire = getattr(hazard, "fire", set())

        # ---- Route planning ------------------------------------------
        if disoriented:
            self.lost_time += dt
            if not self.path and on_floor_cell:
                step = self._lost_step(environment, fire, current, other_agents)
                if step is not None:
                    self.path = [step]
        else:
            self.replan_timer -= dt
            self.reroute_timer -= dt

            next_blocked = bool(self.path) and (
                not environment.is_walkable(normalize_cell(self.path[0]))
                or normalize_cell(self.path[0]) in fire
            )
            # A trapped occupant retries on the replan timer only.
            needs_route = not self.path and self.status != "trapped"

            # Normally routes are planned from level ground; someone left on a
            # stair flight with no route at all plans from there (the stair
            # links make that safe) instead of staying stuck.
            stranded = not self.path and not on_floor_cell
            if (needs_route or self.replan_timer <= 0 or next_blocked) and (on_floor_cell or stranded):
                self._replan(environment, hazard)
                self.replan_timer = REPLAN_INTERVAL

            if self.reroute_timer <= 0 and on_floor_cell:
                leader = self._group_leader()
                if leader is None:
                    self._consider_reroute(environment, hazard)
                elif leader.exit_choice and leader.exit_choice != self.exit_choice \
                        and not self._wants_refuge():
                    self.exit_choice = leader.exit_choice      # stay with the group
                    self._replan(environment, hazard)
                self.reroute_timer = REROUTE_INTERVAL

        refuge_goals = self._refuge_goals(environment) if self._wants_refuge() else []
        if refuge_goals and current in refuge_goals:
            self.awaiting_rescue = True
            self.status = "awaiting_rescue"
            self.state = "Awaiting rescue"
            self.path = []
            return

        if not self.path:
            if not disoriented:
                self.status = "trapped"
                self.state = "Trapped"
                # Shelter in place: go to the safest reachable room and wait
                # there for the firefighters. If no shelter can be found,
                # refuge rule: step to the adjacent cell with the lowest
                # hazard (retreat from fire).
                if self.escorted_by is None and self._update_shelter(
                        environment, hazard, current, on_floor_cell, other_agents):
                    return
                if not self.path and on_floor_cell:
                    refuge = self._refuge_step(environment, hazard, current)
                    if refuge is not None:
                        self.path = [refuge]
            if not self.path:
                return
        elif normalize_cell(self.path[-1]) in goals_all or refuge_goals:
            self.status = "evacuating"
            self.sheltering = False
            self.shelter_cell = None

        # ---- Keeping together with the group ---------------------------
        if self._group_wait(dt, environment, current, on_floor_cell):
            self.state = "Waiting for group"
            return

        # ---- Occupants force a jammed door / shift debris themselves ----
        if self.escorted_by is None and self.path and hasattr(hazard, "civilian_work"):
            nxt = normalize_cell(self.path[0])
            what = hazard.obstruction(nxt)
            if what is not None:
                result = hazard.civilian_work(nxt, dt)
                self.state = "Forcing the jammed door" if what == "door" else "Clearing debris"
                if result == "impossible":
                    self.cant_clear.add(nxt)
                    self.path = []
                    self.self_rescue = None
                    self._show("Can't move it - calling for help", 4.0)
                    self.replan_timer = REPLAN_INTERVAL
                return

        # ---- A rescuer clears the way for the person they escort --------
        if self.escorted_by is not None and self.path and hasattr(hazard, "obstruction"):
            nxt = normalize_cell(self.path[0])
            what = hazard.obstruction(nxt)
            if what is not None:
                ff = self.escorted_by
                from hazards.earthquake import FORCE_DOOR_TIME, CLEAR_DEBRIS_TIME
                need = FORCE_DOOR_TIME if what == "door" else CLEAR_DEBRIS_TIME
                ff.work_timer = getattr(ff, "work_timer", 0.0) + dt
                ff.state = "Forcing a jammed door" if what == "door" else "Clearing debris"
                self.state = "Waiting - rescuer clearing the way"
                if ff.work_timer >= need:
                    hazard.clear(nxt)
                    ff.work_timer = 0.0
                    ff.forced = getattr(ff, "forced", 0) + 1
                return

        # ---- Movement -------------------------------------------------
        self._maybe_fall(dt, environment, crowd)
        if self.incapacitated:
            return

        self.speed = self._effective_speed(environment, crowd)
        self.speed = self._group_speed(self.speed)
        if self.in_counterflow:
            self.counterflow_time += dt
        goals = goals_all + refuge_goals
        result = self.advance(dt, environment, self.speed, occupancy,
                              other_agents, goals)

        if result == "goal":
            if self.cell in goals_all:
                self.mark_evacuated(self.cell, rescued=self.escorted_by is not None)
            else:
                self.awaiting_rescue = True
                self.status = "awaiting_rescue"
                self.state = "Awaiting rescue"
                self.path = []
            return

        # ---- Visible behaviour label ----------------------------------
        if result == "blocked":
            self.state = "Congested"
        elif self.status == "trapped":
            self.state = "Moving to shelter" if self.shelter_cell is not None else "Trapped"
        elif self.escorted_by is not None:
            self.state = "Escorted"
        elif disoriented:
            self.state = "Following" if self.following is not None else "Disoriented"
        elif self.crawling:
            self.state = "Crawling"
        elif self.label_timer > 0.0 and self.label:
            self.state = self.label
        elif self.panic >= RUN_PANIC_THRESHOLD:
            self.state = "Running"
        else:
            self.state = "Walking"