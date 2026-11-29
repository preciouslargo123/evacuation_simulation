"""
Earthquake hazard: ground shaking, non-structural damage, aftershocks,
power loss and fire following the earthquake.

The class extends FireHazard so that smoke, fire spread, sprinklers and
firefighting keep working unchanged: the fire part simply stays dormant
(nothing burning) unless the earthquake ignites a fire.

MODEL (published relations marked [P], modelling assumptions [A])
---------------------------------------------------------------------
Shaking strength
  * Input: PHIVOLCS Earthquake Intensity Scale (PEIS) V-IX at the site.
  * PEIS -> Modified Mercalli (MMI): PHIVOLCS equivalence table [P]
    (I-VII equal; VIII ~ MMI VIII-IX; IX ~ MMI X-XI, capped at X here,
    the top of the conversion's data range).
  * MMI -> peak ground acceleration (PGA): inverse of Worden et al. (2012),
    the conversion used by USGS ShakeMap [P]:
        MMI = 1.78 + 1.55 log10(PGA)  for MMI <= 4.22
        MMI = -1.60 + 3.70 log10(PGA) above            (PGA in cm/s^2)
  * Peak floor acceleration (PFA) = PGA x (1 + 2 z/h), z = height of the
    floor slab, h = roof height - the amplification term of ASCE 7-16
    Eq. 13.3-1 for non-structural components [P]. Upper floors shake more,
    matching PEIS VII "people find it difficult to stand in upper floors".
  * Time history: envelope rising over 2 s, strong phase for 70 % of the
    duration, then decaying [A]. Duration is a setting (default 25 s).

What breaks inside (per room, every shock)
  * Acceleration-sensitive non-structural damage (ceilings, light fixtures,
    equipment, contents): HAZUS lognormal fragility, Moderate-Code concrete
    frame (C1L, Table 5-32) [P]: medians 0.25 / 0.50 / 1.00 / 2.00 g for
    slight / moderate / extensive / complete, beta 0.66.
  * Damage-state descriptions (HAZUS 5.3.3.2) [P] turned into falling
    objects [A]: slight = a few ceiling tiles; moderate = more tiles, some
    light fixtures; extensive = ceiling partly down, fixtures, heavy pieces;
    complete = many fixtures and heavy pieces. Share of floor cells hit and
    share of heavy debris that blocks the way are assumptions (FALL_SHARE,
    HEAVY_SHARE, BLOCK_SHARE).
  * Tall unanchored furniture (bookshelves, cabinets) topples with a
    lognormal probability, median PFA 0.5 g, beta 0.6 [A] (PEIS VII: "heavy
    objects and furniture overturn or topple" [P]).
  * Door frames distort at extensive/complete damage: room doors may jam
    (JAM_MEDIAN_G, JAM_BETA, JAM_MAX) at random times during the shaking [A].
    Occupants try to force a jammed door themselves first.
  * PEIS IX only: a stair flight may be damaged and impassable
    (STAIR_DAMAGE_PROBABILITY) [A] (stair failures were seen in the 2011
    Christchurch earthquake).

Aftershocks
  * Largest aftershock about 1.2 magnitude units below the mainshock
    (Bath's law) [P], felt here about one PEIS level lower [A].
  * Times drawn from the modified Omori (Utsu) law, n(t) ~ 1/(c + t)^p,
    p = 1.1, c = 30 s [P form, A values].

Utilities
  * Lifts: seismic switch stops the cars at the next floor, doors open,
    out of service (ASME A17.1 seismic operation) [P practice].
  * Building power lost with probability Phi(ln(PGA/0.20)/0.6) during the
    strong shaking [A].

Fire following the earthquake (setting eq_fire)
  * 0 = never; 1 = HAZUS ignition rate [P]: ignitions per million sq ft
    of floor area = -0.025 + 0.59 PGA - 0.29 PGA^2 (PGA in g), so the chance
    for this building = 1 - exp(-rate x floor area); 2 = a fire always
    breaks out (gas leak or damaged wiring) [scenario].
  * Ignition 5-90 s after the shaking stops [A], in the pantry, server room
    or cafeteria kitchen.
"""
import math
import random

import numpy as np

from .fire import FireHazard

# ---------------------------------------------------------------------
# PARAMETERS
# ---------------------------------------------------------------------
PEIS_NAMES = {5: "Strong", 6: "Very strong", 7: "Destructive",
              8: "Very destructive", 9: "Devastating"}
PEIS_TO_MMI = {5: 5.0, 6: 6.0, 7: 7.0, 8: 8.5, 9: 10.0}

QUAKE_START = 3.0               # s: the run opens with a few calm seconds
# Earthquake alarm (as in PHIVOLCS / NSED drills: one signal for the
# earthquake - drop, cover and hold - and another to evacuate once the
# shaking stops) [A]. Without early warning, the building alarm / PA sounds
# shortly after strong shaking is felt. With an earthquake early warning
# (phone alert / building receiver) it sounds a few seconds BEFORE the
# strong shaking arrives - lead times of a few seconds are typical near the
# epicentre [A].
ALARM_DETECT_DELAY = 1.0        # s after the shaking starts
WARNING_AT = 2.0                # s: when an early warning arrives
EEW_LEAD = (3.0, 10.0)          # s of warning before the shaking
RAMP_TIME = 2.0                 # s to reach the strong phase
STRONG_SHARE = 0.70             # share of the duration at full strength
FELT_G = 0.02                   # g: shaking people notice
SEISMIC_SWITCH_G = 0.05         # g: lift seismic switch trips

# HAZUS acceleration-sensitive non-structural fragility (Moderate-Code C1L)
NS_MEDIANS = (0.25, 0.50, 1.00, 2.00)
NS_BETA = 0.66
DS_NAMES = ("none", "slight", "moderate", "extensive", "complete")

# Falling objects per damage state (index = damage state 0..4) [A]
FALL_SHARE = (0.0, 0.03, 0.08, 0.16, 0.28)     # share of a room's floor cells hit
FIXTURE_SHARE = (0.0, 0.0, 0.30, 0.35, 0.35)   # of the falls: light fixtures
HEAVY_SHARE = (0.0, 0.0, 0.0, 0.25, 0.45)      # of the falls: heavy pieces
BLOCK_SHARE = 0.55                             # heavy pieces that block a cell
# Door jamming (drift-sensitive: frames distort) [A]: every room door has its
# own chance, rising smoothly with the floor acceleration (lognormal curve),
# times its own stiffness (some frames bind more easily). Each jam happens at
# a random moment during the shaking; aftershocks can jam more doors.
JAM_MEDIAN_G = 0.90
JAM_BETA = 0.60
JAM_MAX = 0.60
JAM_STIFFNESS = (0.4, 1.6)

TOPPLE_MEDIAN_G = 0.50
TOPPLE_BETA = 0.60
TALL_FURNITURE = ("bookshelf", "cabinet")

STAIR_DAMAGE_PEIS = 9
STAIR_DAMAGE_PROBABILITY = 0.30

POWER_MEDIAN_G = 0.20
POWER_BETA = 0.60

OMORI_P = 1.1
OMORI_C = 30.0                  # s
AFTERSHOCK_DURATION = (6.0, 12.0)
AFTERSHOCK_WINDOW = (45.0, 420.0)  # s after the mainshock ends

IGNITION_DELAY = (5.0, 90.0)    # s after the shaking stops
SQFT_PER_M2 = 10.7639

# Debris on the floor: speed factor and route cost
SPEED_TILES = 0.85
SPEED_RUBBLE = 0.45
COST_RUBBLE = 4.0

# Emergency response after an earthquake [A]: services are only sent when a
# report comes in (fire, trapped / missing / dead people, or injured people
# for an ambulance), and they take longer because the whole city is calling
# and roads may be damaged.
QUAKE_RESPONSE_FACTOR = 1.5
REPORT_DELAY = (20.0, 90.0)       # s until someone trapped under debris is reported
MISSING_AFTER = 120.0             # s after the shaking: still inside -> reported missing

# Self-help by occupants [A]. After the 1995 Kobe earthquake most people who
# were rescued were rescued by the people around them, not by emergency
# services. Occupants therefore try first: force a jammed door, shift
# debris, lift debris off a trapped colleague. Bare hands are slower than
# rescue tools, and some jobs are beyond them (then they call for help).
CIVILIAN_DOOR_TIME = (30.0, 90.0)     # s of work to force a jammed door
CIVILIAN_DEBRIS_TIME = (20.0, 60.0)   # s to shift a blocking pile
CIVILIAN_FREE_TIME = (40.0, 120.0)    # s to lift debris off someone
DOOR_TOO_STUCK = 0.35                 # doors bare hands cannot open
DEBRIS_TOO_HEAVY = 0.35               # piles too heavy to move by hand
PIN_TOO_HEAVY = 0.40                  # people too badly pinned to free by hand
CIVILIAN_GIVE_UP = 60.0               # s of bare-hand trying before escalating
# When bare hands are not enough they escalate: break the door panel with a
# fire extinguisher or a chair, break debris up and move it piece by piece,
# lever debris off a colleague with a desk leg. Only if that fails too do
# they wait for the rescue team [A].
TOOL_DOOR_TIME = (60.0, 150.0)
TOOL_DEBRIS_TIME = (60.0, 150.0)
TOOL_FREE_TIME = (60.0, 150.0)
TOOL_FAILS = 0.15                     # jobs still beyond them
TOOL_GIVE_UP = 90.0
HELP_SHARE = 0.75                     # able people nearby who help (wardens always)
HELP_RADIUS = 16                      # cells (same floor)
MAX_HELPERS = 2                       # per trapped person
FIRST_AID_TIME = 30.0                 # s with a badly hurt colleague before going for help

# Rescue work (used by the responders)
FORCE_DOOR_TIME = 20.0          # s to force a jammed door
CLEAR_DEBRIS_TIME = 12.0        # s to clear a blocked cell
EXTRICATE_TIME = 45.0           # s to free someone pinned under debris


# ---------------------------------------------------------------------
# PUBLISHED RELATIONS
# ---------------------------------------------------------------------
def _phi(x):
    """Standard normal cumulative distribution."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def pga_from_mmi(mmi):
    """PGA in g from MMI, inverse of Worden et al. (2012)."""
    if mmi <= 4.22:
        log_pga = (mmi - 1.78) / 1.55
    else:
        log_pga = (mmi + 1.60) / 3.70
    return 10.0 ** log_pga / 981.0


def pga_from_peis(peis):
    return pga_from_mmi(PEIS_TO_MMI[int(peis)])


def floor_amplification(floor, floors):
    """ASCE 7-16 Eq. 13.3-1 term (1 + 2 z/h): floor slab height z, roof h."""
    return 1.0 + 2.0 * floor / max(1, floors)


def damage_probabilities(pfa):
    """P(damage state >= slight, moderate, extensive, complete) at a PFA (g)."""
    if pfa <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [_phi(math.log(pfa / m) / NS_BETA) for m in NS_MEDIANS]


def hazus_ignition_rate(pga):
    """HAZUS fire-following-earthquake ignitions per million sq ft of floor."""
    return max(0.0, -0.025 + 0.59 * pga - 0.29 * pga * pga)


def lower_peis(peis, steps=1):
    return max(5, int(peis) - steps)


# ---------------------------------------------------------------------
class EarthquakeHazard(FireHazard):
    name = "Earthquake"

    def __init__(self, environment, peis=7, duration=25.0, aftershocks=True,
                 fire_mode=1, ignition_cell=None, rng=None, sprinklers=False,
                 spread_multiplier=1.0, smoke_multiplier=1.0, early_warning=False):
        super().__init__(environment, origin=ignition_cell, rng=rng,
                         spread_multiplier=spread_multiplier,
                         smoke_multiplier=smoke_multiplier, sprinklers=sprinklers)
        # Own random numbers (derived from the fire seed): the earthquake
        # draws never shift the shared stream used by the rest of the run.
        self.qrng = random.Random((self._fire_seed * 2654435761 + 977) & 0xFFFFFFFF)
        self.peis = int(peis)
        self.mmi = PEIS_TO_MMI[self.peis]
        self.pga = pga_from_peis(self.peis)
        self.duration = float(duration)
        self.floors = environment.floors
        self.amp = [floor_amplification(f, self.floors) for f in range(self.floors)]

        # The fire part starts dormant: nothing burns until an ignition.
        self.burning[:] = False
        self.floors_reached = set()
        self.ignited = False
        self.fire_mode = int(fire_mode)
        self.ignition_time = None
        self.ignition_probability = 0.0

        # Earthquake alarm / early warning.
        self.early_warning = bool(early_warning)
        if self.early_warning:
            self.warning_lead = self.qrng.uniform(*EEW_LEAD)
            self.quake_start = WARNING_AT + self.warning_lead
            self.alarm_time = WARNING_AT
        else:
            self.warning_lead = 0.0
            self.quake_start = QUAKE_START
            self.alarm_time = QUAKE_START + ALARM_DETECT_DELAY
        self._alarm_logged = False

        # Shocks: mainshock + aftershocks (start, duration, PGA, PEIS, label)
        self.shocks = [(self.quake_start, self.duration, self.pga, self.peis, "main")]
        self.shake_end = self.quake_start + self.duration
        if aftershocks:
            self._plan_aftershocks()

        # Damage bookkeeping
        self.zone_ds = np.zeros(len(self.zones), dtype=int)
        self.pending = []          # (time, cell, kind) still to come down, in time order
        self.landed = []           # [f, x, y, kind, time] for the renderer/report
        self.new_falls = []        # landed this step (engine applies injuries)
        self.debris = {}           # cell -> "tiles" / "rubble" / "blocked"
        self.jammed = set()        # door cells that will not open
        self.jammed_rooms = []
        self.jammed_total = 0      # doors that jammed (some may be forced later)
        self.pending_jams = []     # (time, door, room, floor) still to happen
        self._jam_planned = set()
        self.door_stiffness = {}
        self.civ_tasks = {}        # cell -> [work needed, possible by hand, work done]
        self.collapsed = set()     # stair cells destroyed (never passable)
        self.toppled = []          # (from_cell, to_cell, kind)
        self.power_cut_time = None
        self.lifts_stopped = False
        self.quake_events = []
        self.max_pfa = [0.0] * self.floors
        self._shock_done = set()
        self.phase = "calm"
        self.aftershock_now = None

        self._plan_power()
        self._plan_fire()
        self.blocked_debris = set()
        self.env.jammed = self.jammed
        self.env.collapsed = self.collapsed
        self.env.debris_blocked = self.blocked_debris
        self.env.rescuer_pass = False
        self.event = "Normal working day"
        self._export()

    # -----------------------------------------------------------------
    # PLANNING (done once, from the hazard's own random numbers)
    # -----------------------------------------------------------------
    def _plan_aftershocks(self):
        """Felt aftershocks: count from the PEIS level, times from Omori."""
        rng = self.qrng
        n = {5: 0, 6: 1, 7: 1, 8: 2, 9: 3}[self.peis] + (1 if rng.random() < 0.5 else 0)
        lo, hi = AFTERSHOCK_WINDOW

        def omori_time():
            # Inverse-CDF sample of 1/(c+t)^p on [lo, hi].
            a = (OMORI_C + lo) ** (1 - OMORI_P)
            b = (OMORI_C + hi) ** (1 - OMORI_P)
            u = rng.random()
            return (a + u * (b - a)) ** (1 / (1 - OMORI_P)) - OMORI_C

        times = sorted(omori_time() for _ in range(n))
        for i, t in enumerate(times):
            # Largest aftershock one PEIS level lower (Bath), others two.
            level = lower_peis(self.peis, 1 if i == 0 else 2)
            if level < 5:
                continue
            start = self.shake_end + t
            dur = rng.uniform(*AFTERSHOCK_DURATION)
            self.shocks.append((start, dur, pga_from_peis(level), level, "aftershock"))
        self.shocks.sort()

    def _plan_power(self):
        p = _phi(math.log(self.pga / POWER_MEDIAN_G) / POWER_BETA)
        self.power_probability = p
        if self.qrng.random() < p:
            self.power_cut_time = self.quake_start + self.qrng.uniform(RAMP_TIME,
                                                                       self.duration * STRONG_SHARE)

    def _plan_fire(self):
        area_m2 = float(self.open.sum()) * 0.25
        msf = area_m2 * SQFT_PER_M2 / 1e6
        rate = hazus_ignition_rate(self.pga) * msf
        self.hazus_probability = 1.0 - math.exp(-rate)
        u = self.qrng.random()
        if self.fire_mode == 2:
            self.ignition_probability = 1.0
        elif self.fire_mode == 1:
            self.ignition_probability = self.hazus_probability
        else:
            self.ignition_probability = 0.0
        if u < self.ignition_probability:
            self.ignition_time = self.shake_end + self.qrng.uniform(*IGNITION_DELAY)

    def _plan_damage(self, start, duration, pga, label):
        """Sample damage for one shock and schedule what falls when."""
        rng = self.qrng
        env = self.env
        end = start + duration
        events = []
        new_ds = np.zeros(len(self.zones), dtype=int)
        for k, z in enumerate(self.zones):
            f = z["floor"]
            pfa = pga * self.amp[f]
            probs = damage_probabilities(pfa)
            u = rng.random()
            ds = sum(1 for p in probs if p > u)
            new_ds[k] = ds
            old = int(self.zone_ds[k])
            if ds <= old:
                continue                       # already damaged at least this much
            # Only the extra damage falls now.
            share = FALL_SHARE[ds] - FALL_SHARE[old]
            cells = [tuple(int(v) for v in c) for c in np.argwhere(self.zone == k)]
            cells = [c for c in cells if env.is_walkable(c)
                     and c not in env.stair_flights and c not in env.exits]
            n = int(round(share * len(cells)))
            rng.shuffle(cells)
            for c in cells[:n]:
                r = rng.random()
                if c in env.staircases:
                    kind = "tiles"            # stairwells: few ceiling fittings
                elif r < HEAVY_SHARE[ds]:
                    kind = "heavy"
                elif r < HEAVY_SHARE[ds] + FIXTURE_SHARE[ds]:
                    kind = "fixture"
                else:
                    kind = "tiles"
                # Most things come down in the strong phase.
                t = start + RAMP_TIME + rng.random() ** 1.5 * (duration * STRONG_SHARE)
                self.pending.append((min(t, end), c, kind))
            self.zone_ds[k] = ds
            if ds >= 2 and z["name"] != "corridor":
                events.append(f"{z['name']}, floor {f + 1}: {DS_NAMES[ds]} damage to "
                              "ceilings and fittings")
            # Room doors may jam when the frames distort: each door its own
            # chance and its own moment during the shaking.
            if z["name"] != "corridor":
                base = _phi(math.log(max(pfa, 1e-6) / JAM_MEDIAN_G) / JAM_BETA) * JAM_MAX
                for door in self._room_doors(k):
                    if door in self.jammed or door in self._jam_planned:
                        continue
                    stiff = self.door_stiffness.setdefault(door, rng.uniform(*JAM_STIFFNESS))
                    if rng.random() < min(0.95, base * stiff):
                        when = start + rng.uniform(RAMP_TIME, duration)
                        self.pending_jams.append((when, door, z["name"], f))
                        self._jam_planned.add(door)
        # Tall furniture topples.
        for cell, kind in sorted(env.furniture.items()):
            if kind not in TALL_FURNITURE or cell in {t[0] for t in self.toppled}:
                continue
            pfa = pga * self.amp[cell[0]]
            p = _phi(math.log(max(pfa, 1e-6) / TOPPLE_MEDIAN_G) / TOPPLE_BETA)
            if rng.random() < p:
                f, x, y = cell
                options = [(f, x + 1, y), (f, x - 1, y), (f, x, y + 1), (f, x, y - 1)]
                options = [c for c in options if env.is_walkable(c)
                           and c not in env.stair_flights and c not in env.exits]
                if options:
                    to = rng.choice(options)
                    t = start + RAMP_TIME + rng.random() * duration * STRONG_SHARE
                    self.pending.append((min(t, end), to, "shelf"))
                    self.toppled.append((cell, to, kind))
        # Stair damage in the strongest shaking.
        if label == "main" and self.peis >= STAIR_DAMAGE_PEIS:
            for core in getattr(env, "stair_cores", []):
                if rng.random() < STAIR_DAMAGE_PROBABILITY:
                    flights = sorted(c for c in env.stair_flights
                                     if self._in_core(c, core) and c[0] == 1)
                    if not flights:
                        flights = sorted(c for c in env.stair_flights if self._in_core(c, core))
                    if flights:
                        self.collapsed.update(flights[:3])
                        events.append(f"{self._core_name(core)} damaged between floors - "
                                      "flight impassable")
        self.pending.sort(key=lambda e: e[0])
        return events

    def _room_doors(self, k):
        """Door cells that open into zone k (not stair doors, not exits)."""
        env = self.env
        F, W, H = self.zone.shape
        out = []
        for (f, x, y) in sorted(getattr(env, "doors", ())):
            if (f, x, y) in env.exits:
                continue
            near = [(f, x + 1, y), (f, x - 1, y), (f, x, y + 1), (f, x, y - 1)]
            if any(c in env.staircases for c in near):
                continue
            if any(0 <= c[1] < W and 0 <= c[2] < H and self.zone[c] == k for c in near):
                out.append((f, x, y))
        return out

    @staticmethod
    def _in_core(cell, core):
        return (core["west_x"] <= cell[1] <= core["east_x"]
                and core["ya"] <= cell[2] <= core["ya"] + 3)

    @staticmethod
    def _core_name(core):
        return str(core.get("name", "Stair"))

    # -----------------------------------------------------------------
    # SHAKING
    # -----------------------------------------------------------------
    @staticmethod
    def _envelope(t, start, duration):
        u = t - start
        if u <= 0 or u >= duration:
            return 0.0
        if u < RAMP_TIME:
            return u / RAMP_TIME
        strong = duration * STRONG_SHARE
        if u <= strong:
            return 1.0
        return max(0.0, 1.0 - (u - strong) / (duration - strong))

    def ground_level(self, t=None):
        """Ground acceleration (g) now, and the shock causing it."""
        t = self.elapsed if t is None else t
        best, which = 0.0, None
        for shock in self.shocks:
            start, dur, pga, peis, label = shock
            a = pga * self._envelope(t, start, dur)
            if a > best:
                best, which = a, shock
        return best, which

    def pfa(self, floor, t=None):
        level, _ = self.ground_level(t)
        return level * self.amp[int(floor)]

    @property
    def quake_level(self):
        return self.ground_level()[0]

    @property
    def quake_alarm(self):
        """The earthquake alarm is sounding (warning, or shaking after it
        was detected): people drop, cover and hold."""
        t = self.elapsed
        if t < self.alarm_time:
            return False
        if self.phase == "warning":
            return True
        return self.phase in ("shaking", "aftershock") and self.quake_level >= FELT_G

    @property
    def shaking(self):
        return self.quake_level >= FELT_G

    # -----------------------------------------------------------------
    # UPDATE
    # -----------------------------------------------------------------
    def update(self, dt):
        # Fire, smoke and sprinklers (idle until an ignition).
        super().update(dt)
        t = self.elapsed
        self.new_falls = []
        level, shock = self.ground_level(t)
        for f in range(self.floors):
            self.max_pfa[f] = max(self.max_pfa[f], level * self.amp[f])

        # A shock begins: work out what it breaks.
        for s in self.shocks:
            start, dur, pga, peis, label = s
            if s not in self._shock_done and t >= start:
                self._shock_done.add(s)
                if label == "main":
                    self.quake_events.append(
                        f"EARTHQUAKE - PEIS {self._roman(peis)} ({PEIS_NAMES[peis]}): "
                        f"ground shaking {pga:.2f} g, up to {pga * self.amp[-1]:.2f} g on the "
                        "top floor - DROP, COVER AND HOLD")
                else:
                    self.quake_events.append(
                        f"AFTERSHOCK - PEIS {self._roman(peis)} ({PEIS_NAMES[peis]}) - "
                        "drop, cover and hold again")
                self.quake_events.extend(self._plan_damage(start, dur, pga, label))

        # Things come down.
        while self.pending and self.pending[0][0] <= t:
            when, cell, kind = self.pending.pop(0)
            self._land(cell, kind, when)

        # The earthquake alarm sounds.
        if not self._alarm_logged and t >= self.alarm_time:
            self._alarm_logged = True
            if self.early_warning:
                self.quake_events.append(
                    f"EARTHQUAKE EARLY WARNING: strong shaking expected in about "
                    f"{self.warning_lead:.0f} s - alarm sounds: DROP, COVER AND HOLD")
            else:
                self.quake_events.append("Earthquake alarm / PA: \"Earthquake! Drop, cover "
                                         "and hold!\"")

        # Doors that bind now.
        self.pending_jams.sort(key=lambda e: e[0])
        while self.pending_jams and self.pending_jams[0][0] <= t:
            when, door, room, f = self.pending_jams.pop(0)
            self._jam_planned.discard(door)
            if door in self.jammed:
                continue
            self.jammed.add(door)
            self.jammed_total += 1
            if (room, f) not in self.jammed_rooms:
                self.jammed_rooms.append((room, f))
            self.quake_events.append(f"Door of {room} (floor {f + 1}) jammed by the shaking")

        # Shaking phase for the display.
        if shock is not None and level >= FELT_G:
            self.phase = "aftershock" if shock[4] == "aftershock" else "shaking"
            self.aftershock_now = shock if shock[4] == "aftershock" else None
        elif t < self.quake_start:
            self.phase = "warning" if self.early_warning and t >= self.alarm_time else "calm"
        else:
            if self.phase == "shaking":
                self.quake_events.append(
                    "Shaking stopped - EVACUATE by the stairs (lifts out of service), "
                    "watch for falling debris")
            elif self.phase == "aftershock":
                self.quake_events.append("Aftershock over - continue evacuating")
            self.phase = "after"
            self.aftershock_now = None

        # Lifts and power.
        if not self.lifts_stopped and level >= SEISMIC_SWITCH_G:
            self.lifts_stopped = True
        if self.ignition_time is not None and not self.ignited and t >= self.ignition_time:
            self._ignite()
        self._quake_event_text(level)

    def _land(self, cell, kind, when):
        """An object hits the floor: debris, and maybe a blocked cell."""
        cell = tuple(int(v) for v in cell)
        if cell in self.collapsed:
            return
        if kind in ("heavy", "shelf"):
            blocks = kind == "shelf" or self.qrng.random() < BLOCK_SHARE
            state = "blocked" if blocks else "rubble"
        elif kind == "fixture":
            state = "rubble" if self.debris.get(cell) not in ("blocked",) else "blocked"
        else:
            state = self.debris.get(cell, "tiles")
        order = {"tiles": 0, "rubble": 1, "blocked": 2}
        if order.get(state, 0) >= order.get(self.debris.get(cell, "tiles"), 0):
            self.debris[cell] = state
        if self.debris.get(cell) == "blocked":
            self.blocked_debris.add(cell)
        if kind == "shelf":
            for frm, to, _ in self.toppled:
                if to == cell:
                    self.env.furniture_state[frm] = "toppled"      # drawn lying down
        self.landed.append([cell[0], cell[1], cell[2], kind, round(when, 2)])
        self.new_falls.append((cell, kind))

    def occupied_block(self, cell):
        """A person is standing where heavy debris landed: it lies around
        them instead of filling the cell (engine calls this)."""
        if self.debris.get(cell) == "blocked":
            self.debris[cell] = "rubble"
        self.blocked_debris.discard(cell)

    def _ignite(self):
        self.ignited = True
        o = self.origin
        self.burning[o] = True
        self.fuel[o] = max(self.fuel[o], 1.0)
        self.floors_reached = {o[0]}
        self.ignition_age = 0.0
        self._export()
        cause = "damaged wiring" if "SERVER" in self.origin_label else "gas leak"
        self.quake_events.append(f"FIRE after the earthquake: {cause} ignited - "
                                 f"{self.origin_label.title()}")

    def _quake_event_text(self, level):
        if self.ignited and self.fire:
            return                                   # FireHazard's own fire text
        roman = self._roman(self.peis)
        if self.phase == "calm":
            self.event = "Normal working day"
        elif self.phase == "warning":
            left = max(0.0, self.quake_start - self.elapsed)
            self.event = (f"EARTHQUAKE EARLY WARNING - shaking in {left:.0f} s - "
                          "DROP, COVER AND HOLD")
        elif self.phase == "shaking":
            self.event = (f"EARTHQUAKE - PEIS {roman} {PEIS_NAMES[self.peis].upper()} - "
                          "DROP, COVER AND HOLD")
        elif self.phase == "aftershock":
            p = self.aftershock_now[3]
            self.event = f"AFTERSHOCK - PEIS {self._roman(p)} - DROP, COVER AND HOLD"
        else:
            blocked = sum(1 for v in self.debris.values() if v == "blocked")
            bits = []
            if self.landed:
                bits.append(f"{len(self.landed)} objects fell")
            if blocked:
                bits.append(f"{blocked} spots blocked")
            if self.jammed:
                bits.append(f"{len(self.jammed)} doors jammed")
            self.event = ("SHAKING STOPPED - EVACUATE" + (" - " + ", ".join(bits) if bits else ""))

    @staticmethod
    def _roman(n):
        return {5: "V", 6: "VI", 7: "VII", 8: "VIII", 9: "IX"}.get(int(n), str(n))

    # -----------------------------------------------------------------
    # QUERIES used by agents, responders and the renderer
    # -----------------------------------------------------------------
    def speed_factor(self, cell):
        state = self.debris.get(cell)
        if state == "tiles":
            return SPEED_TILES
        if state in ("rubble", "blocked"):
            return SPEED_RUBBLE
        return 1.0

    def cost_at(self, cell):
        base = super().cost_at(cell)
        if self.debris.get(cell) == "rubble":
            base += COST_RUBBLE
        return base

    def blocked_cells(self):
        """Cells nobody can walk through until cleared (debris)."""
        return set(self.blocked_debris)

    def clear(self, cell, by="rescue"):
        """A blocked cell was cleared or a jammed door forced (by the rescue
        team, or by occupants - they log their own message)."""
        cell = tuple(int(v) for v in cell)
        if cell in self.jammed:
            self.jammed.discard(cell)
            if by == "rescue":
                self.quake_events.append(f"Rescue team forced a jammed door (floor {cell[0] + 1})")
            return True
        if self.debris.get(cell) == "blocked":
            self.debris[cell] = "rubble"
            self.blocked_debris.discard(cell)
            return True
        return False

    def civilian_work(self, cell, dt):
        """Occupants working on a jammed door / blocking pile with bare
        hands. Several people at once add up. Returns 'done', 'working' or
        'impossible' (after they have tried for CIVILIAN_GIVE_UP s)."""
        cell = tuple(int(v) for v in cell)
        what = self.obstruction(cell)
        if what is None:
            return "done"
        task = self.civ_tasks.get(cell)
        rng = self.qrng
        if task is None:
            if what == "door":
                task = [rng.uniform(*CIVILIAN_DOOR_TIME), rng.random() >= DOOR_TOO_STUCK, 0.0, 1]
            else:
                task = [rng.uniform(*CIVILIAN_DEBRIS_TIME), rng.random() >= DEBRIS_TOO_HEAVY, 0.0, 1]
            self.civ_tasks[cell] = task
        task[2] += dt
        if not task[1]:
            if task[3] == 1 and task[2] >= CIVILIAN_GIVE_UP:
                # Bare hands not enough: get a tool and keep going.
                times = TOOL_DOOR_TIME if what == "door" else TOOL_DEBRIS_TIME
                task[:] = [rng.uniform(*times), rng.random() >= TOOL_FAILS, 0.0, 2]
                self.quake_events.append(
                    ("Occupants break the jammed door panel with a fire extinguisher"
                     if what == "door" else "Occupants break the debris up and move it piece by piece")
                    + f" (floor {cell[0] + 1})")
                return "working"
            if task[3] == 2 and task[2] >= TOOL_GIVE_UP:
                return "impossible"
            return "working"
        if task[2] >= task[0]:
            self.clear(cell, by="occupants")
            self.quake_events.append(
                ("Occupants forced a jammed door open" if what == "door"
                 else "Occupants cleared debris from the way out") + f" (floor {cell[0] + 1})")
            return "done"
        return "working"

    def obstruction(self, cell):
        """'door' / 'debris' if rescuers must work before passing, else None."""
        if cell in self.jammed:
            return "door"
        if self.debris.get(cell) == "blocked":
            return "debris"
        return None

    def pop_quake_events(self):
        out, self.quake_events = self.quake_events, []
        return out

    def damage_summary(self):
        counts = [0] * 5
        for k, z in enumerate(self.zones):
            counts[int(self.zone_ds[k])] += 1
        return {DS_NAMES[i]: counts[i] for i in range(5)}