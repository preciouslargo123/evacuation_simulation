import math
import random

import numpy as np

from .base import BaseHazard


# =====================================================================
# FIRE AND SMOKE MODEL PARAMETERS
# ---------------------------------------------------------------------
# Simplified cellular-automaton fire and a diffusion smoke model for an
# educational evacuation simulation. These are modelling assumptions,
# not values from a validated fire-engineering (CFD) model.
# Grid cell = 0.5 m x 0.5 m. Times are in seconds.
# "intensity" scales how fast fire spreads and how much smoke it makes.
# =====================================================================

FIRE_SOURCE = (2, 14, 5)          # default origin: 3rd floor pantry
SOURCE_FUEL = 90.0                # burn time of the ignition source

# Fuel load, expressed as seconds of burning per cell.
FLOOR_FUEL = 70.0                 # floor finishes, small items
FURNITURE_FUEL_PER_HEALTH = 1.8   # e.g. desk health 100 -> 180 s

# Ignitability (0..1). Furniture uses the environment's value.
FLOOR_COMBUSTIBILITY = 0.06
STAIR_COMBUSTIBILITY = 0.01       # concrete stair flights

# Ignition rate per second = SPREAD_RATE * intensity * combustibility
#                            * (number of burning neighbours)
SPREAD_RATE = 0.80

# Vertical fire spread between floors (modelling assumption).
# Once part of a floor is fully involved (most cells around a point are
# burning, i.e. a post-flashover room), fire can reach the floor above:
#   * near the facade: flames leaving broken windows ignite the room
#     above ("leap-frogging"), the main real-world route;
#   * elsewhere: through ceiling/slab penetrations, ducts and shafts
#     (much slower);
#   * downward: burning debris dropping through openings (slowest).
# A window (or slab penetration) only fails after the area under it has
# been fully involved for a while: heat exposure builds up at a rate
# equal to the severity (hazard intensity x fire-spread setting) and the
# barrier fails at BREAKTHROUGH. So the delay before the fire changes
# floor is about BREAKTHROUGH / severity seconds of fully developed fire:
# ~150 s for a low fire, ~90 s moderate, ~45 s severe.
# After that, ignition rate per second of the cell above =
#   VERTICAL_RATE * severity * combustibility(above) * route
VERTICAL_RATE = 0.25
BREAKTHROUGH = 90.0
FULLY_INVOLVED = 6                # of the 9 cells around a point burning
FACADE_DEPTH = 3                  # cells from the outer wall = window zone
INTERIOR_ROUTE = 0.12             # slab penetrations vs. window leap-frog
DOWNWARD_ROUTE = 0.03             # falling debris vs. upward spread (rare)
DOWNWARD_BREAKTHROUGH = 360.0     # floor openings fail much later than windows

# Automatic sprinklers.
# Heads every 2 m under the ceiling of every room and corridor (not in the
# stair cores). Each head opens on its own when its heat-sensitive link
# reaches SPRINKLER_LINK_TEMP:
#   * the gas reaching a head is the hotter of the room's hot layer (MQH)
#     and the ceiling jet of the nearest flames (Alpert's correlations:
#     dT = 16.9 Q^(2/3) / H^(5/3) for r/H <= 0.18, else 5.38 (Q/r)^(2/3) / H;
#     jet speed u = 0.96 (Q/H)^(1/3) for r/H <= 0.15, else
#     0.195 Q^(1/3) H^(1/2) / r^(5/6));
#   * the link heats up with the response time index (RTI) of a
#     quick-response head (Heskestad & Bill): dT_link/dt = sqrt(u)/RTI
#     (T_gas - T_link). So heads near a growing fire open first.
# A zone's system works with probability SPRINKLER_RELIABILITY (NFPA:
# sprinklers operate in about 9 of 10 fires big enough to open them);
# otherwise none of its heads spray (closed valve, fault).
# Each open head wets about 3 x 3 m around it. Sprinklers CONTROL a fire,
# they do not always put it out: what the open heads can absorb
# (HEAD_CAPACITY_KW each, assumed) is compared with the heat release of the
# room fire. If the fire is bigger - because it grew fast, the fire is
# strong, it had flashed over, or more heads opened than the pipes can
# supply (DESIGN_HEADS) - water reaches it in proportion only: fewer cells
# are put out, pre-wetting protects less and the fire can keep spreading.
# Whether the spray can win also follows the "required vs actual delivered
# density" idea (RDD/ADD, FM Global): fuel that burns more intensely per
# m^2 than the system was designed for (DESIGN_HRRPUA) needs more water
# than arrives, and a strong fire plume pushes the drops away before they
# reach the fuel (factor 1 / (1 + Q / PLUME_DRIFT_KW)). A "severe" fire
# (twice the normal heat release per m^2) is therefore often only partly
# controlled and can keep growing.
# Burning fuel shielded under desks and shelves (SHIELDED_SHARE of cells)
# gets only SHIELDED_WATER of the water.
SPRINKLER_LINK_TEMP = 68.0        # C, ordinary-temperature link
SPRINKLER_RTI = 50.0              # (m s)^0.5, quick-response head
SPRINKLER_RELIABILITY = 0.92
SPRINKLER_RATE = 0.12             # per burning cell per s, fire fully under control
HEAD_CAPACITY_KW = 300.0          # fire one open head can control (assumed)
DESIGN_HRRPUA = 300.0             # kW/m^2 the design density copes with (light hazard, assumed)
PLUME_DRIFT_KW = 3000.0           # fire size at which half the spray is blown away (assumed)
FUEL_HRRPUA = 250.0               # kW/m^2 of burning office fuel at strength 1
DESIGN_HEADS = 12                 # heads the water supply can feed at full flow
HEAD_WET_RADIUS = 3               # cells (1.5 m) around a head
SHIELDED_SHARE = 0.2
SHIELDED_WATER = 0.3
PREWET_FACTOR = 0.10              # ignition rate of wetted fuel (full control)
SPRINKLER_SMOKE_FACTOR = 0.5
SPRINKLER_HEAD_SPACING = 4        # cells (2 m) between heads, for drawing

# Furniture next to flames is damaged by heat before it ignites.
RADIANT_FURNITURE_DAMAGE = 1.5    # health per second per burning neighbour

# Smoke quantity per cell; concentration = min(1, quantity)
SMOKE_YIELD = 0.25                # added per second in a burning cell
SMOKE_DIFFUSION = 3.00            # cells^2 per second, same floor
SMOKE_RISE_RATE = 0.60            # per second, upward through stair cores
SMOKE_SINK_RATE = 0.05            # per second, downward through stair cores
SMOKE_LEAKAGE = 0.010             # per second, loss through the envelope
EXIT_VENTING = 1.50               # per second, loss at open exit doors
SMOKE_MIN = 0.015                 # below this a cell is reported as clear

# Stair cores are protected enclosures with self-closing fire doors:
# smoke passes a stair door at this fraction of the normal rate.
STAIR_DOOR_FACTOR = 0.08
# A room door closed by people sheltering behind it: lets only a little
# smoke through, and the fire cannot spread through it until it burns
# through (an ordinary door holds for minutes; DOOR_BURN_THROUGH is the
# time with fire right next to it, compressed like the rest of the model).
CLOSED_DOOR_FACTOR = 0.05
DOOR_BURN_THROUGH = 240.0

MAX_SUBSTEP = 0.05                # numerical stability of diffusion

# --- Room (compartment) temperatures and flashover -------------------
# Each room, and the corridor of each floor, is a compartment. Its hot
# upper-layer temperature is estimated with the McCaffrey-Quintiere-
# Harkleroad (MQH, 1981) correlation for naturally ventilated rooms:
#     dT = 6.85 * ( Q^2 / (A_o * sqrt(H_o) * h_k * A_T) )^(1/3)      [K]
#   Q    heat release rate of the burning cells in the room (kW)
#   A_o  area of the openings (doors, open exits), H_o their height (m)
#   A_T  inside surface area of the room (floor, ceiling, walls) (m^2)
#   h_k  effective heat-transfer coefficient of the walls (kW/m^2K)
# Q is limited by the air the openings can supply (ventilation-controlled
# fire, Q_max ~ 1500 * A_o * sqrt(H_o) kW). Flashover is taken to occur
# when the upper layer reaches 600 C (the usual criterion, with 20 kW/m^2
# at the floor). After flashover all fuel left in the room ignites within
# seconds and the room is "fully developed" (layer ~900 C while fuel lasts).
# The correlation is meant for pre-flashover fires; afterwards the fixed
# fully-developed temperature is used instead.
HRR_PER_CELL = 62.5        # kW: 250 kW/m^2 (office fire, EN 1991-1-2) x 0.25 m^2 cell
CEILING_HEIGHT = 3.0       # m
DOOR_HEIGHT = 2.1          # m
DOOR_CELL_WIDTH = 0.5      # m (one grid cell)
WALL_HK = 0.03             # kW/m^2K: gypsum board, k/thickness (assumed)
VENT_LIMIT = 1500.0        # kW per (A_o sqrt(H_o)), ventilation limit
AMBIENT_TEMP = 20.0        # C
FLASHOVER_TEMP = 600.0     # C, upper-layer flashover criterion
FULLY_DEVELOPED_TEMP = 900.0
FLASHOVER_IGNITION = 0.8   # per s: ignition rate of the room's unburnt fuel
LAYER_RESPONSE = 6.0       # s: lag of the layer temperature (thermal inertia)
# Exposure of a person to the layer (no layer height is modelled):
# standing ~ half the layer's temperature rise, crawling/lying a quarter.
STANDING_EXPOSURE = 0.5
LOW_EXPOSURE = 0.25

# --- Windows failing at flashover -------------------------------------
# When a room with outside windows flashes over, the glass breaks: smoke
# and flames vent through the facade (smoke inside near the windows is
# lost at WINDOW_VENTING per second) and flames leaving the windows heat
# the floor above twice as fast (leap-frogging, WINDOW_LEAPFROG).
WINDOW_VENTING = 0.8
WINDOW_LEAPFROG = 2.0

# --- Stair fire doors propped open -------------------------------------
# Stair doors are self-closing fire doors (smoke passes at
# STAIR_DOOR_FACTOR). A share of them can be wedged open, as often found in
# offices: then smoke flows through them freely.



def alpert_ceiling_jet(q, H, r):
    """Alpert (1972) ceiling jet: gas temperature rise (K) and speed (m/s)
    at radius r (m) under a ceiling H (m) above a fire of q (kW).
    Works on numbers or numpy arrays."""
    q, r = np.asarray(q, float), np.asarray(r, float)
    dT = np.where(r / H <= 0.18, 16.9 * q ** (2 / 3) / H ** (5 / 3),
                  5.38 * (q / r) ** (2 / 3) / H)
    u = np.where(r / H <= 0.15, 0.96 * (q / H) ** (1 / 3),
                 0.195 * q ** (1 / 3) * H ** 0.5 / r ** (5 / 6))
    return dT, u

class FireHazard(BaseHazard):
    """
    Multi-floor fire spread and smoke transport.

    Public interface used by the other modules:
        fire      set of burning cells (floor, x, y)
        burnt     set of burnt-out cells
        smoke     dict cell -> concentration (0..1)
        cost_at(cell)   route cost for pathfinding
        event     status message for the dashboard
    """

    name = "Fire"

    FLOOR_NAMES = ("GROUND FLOOR", "2ND FLOOR", "3RD FLOOR")

    def __init__(
        self,
        environment,
        origin=None,
        spread_multiplier=1.0,
        smoke_multiplier=1.0,
        rng=None,
        sprinklers=False,
    ):
        super().__init__(environment)
        self._py_rng = rng if rng is not None else random
        self.wind = (1, 0)               # kept for compatibility
        self.origin = tuple(origin) if origin is not None else FIRE_SOURCE
        self.spread_multiplier = float(spread_multiplier)
        self.smoke_multiplier = float(smoke_multiplier)
        self.sprinklers_installed = bool(sprinklers)
        self._build_static_fields()
        if not self.burnable[self.origin]:
            raise ValueError(f"Fire origin {self.origin} is not a burnable cell")
        floor = self.origin[0]
        room = environment.room_at(self.origin) or "CORRIDOR"
        if floor < len(self.FLOOR_NAMES):
            floor_name = self.FLOOR_NAMES[floor]
        else:
            floor_name = f"FLOOR {floor + 1}"
        self.origin_label = f"{floor_name} - {room.upper()}"
        self._seed()

    # -------------------------------------------------
    # STATIC FIELDS FROM THE BUILDING
    # -------------------------------------------------

    def _build_static_fields(self):
        env = self.env
        F, W, H = env.floors, env.width, env.height
        shape = (F, W, H)

        walls = env.walls
        voids = getattr(env, "voids", set())
        flights = getattr(env, "stair_flights", set())
        staircases = getattr(env, "staircases", set())

        # Air can occupy any non-wall cell (including slab openings).
        self.open = np.zeros(shape, dtype=bool)
        # Cells that can burn (no wall, not an opening).
        self.burnable = np.zeros(shape, dtype=bool)
        self.stair_core = np.zeros(shape, dtype=bool)
        self.exit_mask = np.zeros(shape, dtype=bool)

        for f in range(F):
            for x in range(W):
                for y in range(H):
                    cell = (f, x, y)
                    if cell in walls:
                        continue
                    self.open[cell] = True
                    if cell not in voids:
                        self.burnable[cell] = True
                    if cell in voids or cell in staircases:
                        self.stair_core[cell] = True

        for cell in env.exits:
            self.exit_mask[cell] = True

        self._flights = flights

        # Fire-door cells at the corridor entrance of each stair core.
        self.stair_door = np.zeros(shape, dtype=bool)
        for core in getattr(env, "stair_cores", []):
            for f in range(F):
                for x in (core["west_x"], core["east_x"]):
                    door = (f, x, core["ya"] - 1)
                    if door in getattr(env, "doors", set()):
                        self.stair_door[door] = True

        # Same-floor adjacency between open cells, for 4 directions, and
        # the smoke-flow weight of each connection (reduced at fire doors).
        self.closed_door = np.zeros(shape, dtype=bool)
        self.door_heat = {}
        self.propped = []
        self._build_smoke_weights()

        # Window zone: burnable cells close to the outer walls.
        d = FACADE_DEPTH
        self.facade = np.zeros(shape, dtype=bool)
        self.facade[:, :d + 1, :] = True
        self.facade[:, W - 1 - d:, :] = True
        self.facade[:, :, :d + 1] = True
        self.facade[:, :, H - 1 - d:] = True
        self.facade &= self.burnable & ~self.stair_core
        # Vertical fire spread never happens inside the protected stair cores.
        self.vertical_burnable = self.burnable & ~self.stair_core
        self.vertical_route = np.where(self.facade, 1.0, INTERIOR_ROUTE)

        # Sprinkler zones: each room, plus the rest of each floor (corridor).
        self.zone = np.full(shape, -1, dtype=int)
        self.zones = []
        env = self.env
        for f in range(F):
            corridor = len(self.zones)
            self.zones.append({"name": "corridor", "floor": f})
            self.corridor_zone = getattr(self, "corridor_zone", {})
            self.corridor_zone[f] = corridor
            for x in range(W):
                for y in range(H):
                    if self.burnable[f, x, y] and not self.stair_core[f, x, y]:
                        self.zone[f, x, y] = corridor
        for (f, name), (x0, y0, x1, y1) in env.rooms.items():
            if "stair" in name.lower():
                continue
            k = len(self.zones)
            self.zones.append({"name": name, "floor": f})
            for x in range(x0, x1 + 1):
                for y in range(y0, y1 + 1):
                    if self.zone[f, x, y] >= 0:
                        self.zone[f, x, y] = k
        for k, z in enumerate(self.zones):
            cells = np.argwhere(self.zone == k)
            heads = []
            for f, x, y in cells:
                if x % SPRINKLER_HEAD_SPACING == 2 and y % SPRINKLER_HEAD_SPACING == 2:
                    heads.append((int(f), int(x), int(y)))
            if not heads and len(cells):
                f, x, y = cells[len(cells) // 2]
                heads.append((int(f), int(x), int(y)))
            z["heads"] = heads

        self._build_compartments()

        # Vertical connection between a stair-core cell and the one above.
        self.vertical = np.zeros(shape, dtype=bool)
        self.vertical[:-1] = (
            self.stair_core[:-1] & self.stair_core[1:]
            & self.open[:-1] & self.open[1:]
        )

    def _build_compartments(self):
        """Floor area, inside surface area and openings of every zone."""
        env = self.env
        n = len(self.zones)
        cell_area = DOOR_CELL_WIDTH ** 2
        counts = np.bincount(self.zone[self.zone >= 0], minlength=n)
        faces = np.zeros(n)
        F, W, H = self.zone.shape
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = np.full(self.zone.shape, -2, dtype=int)
            xs = slice(max(0, -dx), W - max(0, dx)); xd = slice(max(0, dx), W - max(0, -dx))
            ys = slice(max(0, -dy), H - max(0, dy)); yd = slice(max(0, dy), H - max(0, -dy))
            other[:, xs, ys] = self.zone[:, xd, yd]
            edge = (self.zone >= 0) & (other != self.zone)
            faces += np.bincount(self.zone[edge], minlength=n)
        openings = np.zeros(n)
        door_area = DOOR_CELL_WIDTH * DOOR_HEIGHT
        for (f, x, y) in set(getattr(env, "doors", set())) | set(env.exits):
            touched = set()
            for cx, cy in ((x, y), (x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= cx < W and 0 <= cy < H and self.zone[f, cx, cy] >= 0:
                    touched.add(int(self.zone[f, cx, cy]))
            for k in touched:
                openings[k] += door_area
        for k, z in enumerate(self.zones):
            area = counts[k] * cell_area
            perimeter = faces[k] * DOOR_CELL_WIDTH
            z["area"] = float(area)
            z["surface"] = float(2 * area + perimeter * CEILING_HEIGHT)
            z["vent"] = float(max(openings[k], door_area) * math.sqrt(DOOR_HEIGHT))
            z["cells"] = int(counts[k])

    def _step_compartments(self, dt):
        """Upper-layer temperature of every room (MQH) and flashover."""
        n = len(self.zones)
        inside = self.burning & (self.zone >= 0)
        burning = np.bincount(self.zone[inside], minlength=n).astype(float)
        if self.sprinklers_installed and self.wet.any():
            wet = np.bincount(self.zone[inside & self.wet], minlength=n)
            burning -= 0.5 * wet                       # sprayed fuel releases less heat
        self.zone_q = burning * HRR_PER_CELL * self.intensity
        for k, z in enumerate(self.zones):
            if self.flashed[k]:
                share = min(1.0, burning[k] / max(1.0, 0.3 * z["cells"]))
                target = AMBIENT_TEMP + (FULLY_DEVELOPED_TEMP - AMBIENT_TEMP) * share
            elif burning[k] <= 0:
                target = AMBIENT_TEMP
            else:
                q = burning[k] * HRR_PER_CELL * self.intensity
                q = min(q, VENT_LIMIT * z["vent"])
                target = AMBIENT_TEMP + self.mqh_rise(k, q)
                self.zone_hrr[k] = q
            self.layer_temp[k] += (target - self.layer_temp[k]) * min(1.0, dt / LAYER_RESPONSE)
            self.peak_temp[k] = max(self.peak_temp[k], self.layer_temp[k])
            if not self.flashed[k] and self.layer_temp[k] >= FLASHOVER_TEMP:
                self.flashed[k] = True
                self.flashover_events.append((self.elapsed, k))
                self._break_windows(k)

    def _outer_edge(self):
        F, W, H = self.zone.shape
        edge = np.zeros(self.zone.shape, dtype=bool)
        edge[:, :2, :] = True
        edge[:, W - 2:, :] = True
        edge[:, :, :2] = True
        edge[:, :, H - 2:] = True
        return edge & self.burnable & ~self.stair_core

    def _break_windows(self, k):
        """Flashover breaks the room's outside windows (if it has any)."""
        cells = (self.zone == k) & self._outer_edge()
        if not cells.any() or self.zones[k]["name"] == "corridor":
            return
        self.windows_broken[k] = True
        self.window_vent |= cells
        z = self.zones[k]
        self.window_events.append(f"{self.elapsed:6.1f}s Windows of {z['name']} (floor {z['floor'] + 1}) "
                                  "broke: flames and smoke pour out of the facade")

    def window_openings(self):
        """[floor, x, y, nx, ny, flame, smoke] of broken windows (outward
        direction), every 2nd cell. flame and smoke (0..1) follow the hot-gas
        temperature of the room behind the window, so the facade stops burning
        once the room has burnt out or been put out."""
        F, W, H = self.zone.shape
        out = []
        for f, x, y in np.argwhere(self.window_vent):
            if (x + y) % 2:
                continue
            k = int(self.zone[f, x, y])
            temp = float(self.layer_temp[k]) if k >= 0 else 20.0
            flame = min(1.0, max(0.0, (temp - 250.0) / 350.0))
            smoke = min(1.0, max(0.0, (temp - 50.0) / 250.0))
            if smoke <= 0:
                continue
            nx = -1 if x <= 1 else (1 if x >= W - 2 else 0)
            ny = -1 if y <= 1 else (1 if y >= H - 2 else 0)
            out.append([int(f), int(x), int(y), nx, ny, round(flame, 2), round(smoke, 2)])
        return out

    def prop_doors(self, share, rng):
        """Wedge open a share of the stair fire doors (chosen at random)."""
        self.propped = []
        if share <= 0:
            return
        cells = [tuple(int(v) for v in c) for c in np.argwhere(self.stair_door)]
        # A door can be two cells wide: group neighbouring cells.
        doors = []
        for c in sorted(cells):
            for d in doors:
                if any(c[0] == e[0] and abs(c[1] - e[1]) + abs(c[2] - e[2]) == 1 for e in d):
                    d.append(c)
                    break
            else:
                doors.append([c])
        n = int(round(share * len(doors)))
        for d in rng.sample(doors, n):
            for c in d:
                self.stair_door[c] = False
            self.propped.append(d)
        self._build_smoke_weights()

    def room_hrr(self, cell):
        """Heat release rate (kW) of the room containing cell."""
        f, x, y = cell
        k = self.zone[f, x, y]
        return float(self.zone_q[k]) if k >= 0 else 0.0

    def mqh_rise(self, k, q):
        """MQH upper-layer temperature rise (K) of zone k for a fire of q kW."""
        z = self.zones[k]
        return 6.85 * (q * q / (z["vent"] * WALL_HK * z["surface"])) ** (1.0 / 3.0)

    def layer_temperature(self, cell):
        f, x, y = cell
        try:
            k = self.zone[f, x, y]
        except IndexError:
            return AMBIENT_TEMP
        return float(self.layer_temp[k]) if k >= 0 else AMBIENT_TEMP

    def exposure_temperature(self, cell, low=False):
        """Air temperature a person in this cell is exposed to (C)."""
        rise = self.layer_temperature(cell) - AMBIENT_TEMP
        return AMBIENT_TEMP + rise * (LOW_EXPOSURE if low else STANDING_EXPOSURE)

    def pop_flashovers(self):
        out = []
        for t, k in self.flashover_events:
            z = self.zones[k]
            name = "corridor" if z["name"] == "corridor" else z["name"]
            out.append(f"{t:6.1f}s FLASHOVER: {name}, floor {z['floor'] + 1} - hot layer reached "
                       f"{FLASHOVER_TEMP:.0f} C, the whole room is now burning")
        self.flashover_events = []
        out += self.window_events
        self.window_events = []
        return out

    @staticmethod
    def _shift(arr, dx, dy, fill):
        """out[f, x, y] = arr[f, x + dx, y + dy] (fill outside the grid)."""
        out = np.full_like(arr, fill)
        W, H = arr.shape[1], arr.shape[2]
        xs_dst = slice(max(0, -dx), W - max(0, dx))
        xs_src = slice(max(0, dx), W - max(0, -dx))
        ys_dst = slice(max(0, -dy), H - max(0, dy))
        ys_src = slice(max(0, dy), H - max(0, -dy))
        out[:, xs_dst, ys_dst] = arr[:, xs_src, ys_src]
        return out

    # -------------------------------------------------
    # INITIAL CONDITIONS
    # -------------------------------------------------

    def _seed(self):
        env = self.env
        shape = self.open.shape

        # Reproducible random numbers, seeded from the simulation's RNG.
        self._fire_seed = self._py_rng.randrange(2 ** 32)
        self.rng = np.random.default_rng(self._fire_seed)

        self.fuel = np.zeros(shape)
        self.combustibility = np.zeros(shape)

        self.fuel[self.burnable] = FLOOR_FUEL
        self.combustibility[self.burnable] = FLOOR_COMBUSTIBILITY

        for cell in self._flights:
            self.combustibility[cell] = STAIR_COMBUSTIBILITY

        max_health = getattr(env, "furniture_max_health", {})
        for cell in getattr(env, "furniture", {}):
            self.fuel[cell] += FURNITURE_FUEL_PER_HEALTH * max_health.get(cell, 80.0)
            self.combustibility[cell] = env.furniture_combustibility(cell)

        self.burning = np.zeros(shape, dtype=bool)
        self.burnt_mask = np.zeros(shape, dtype=bool)
        self.smoke_field = np.zeros(shape)
        self.extinguished = set()
        self.extinguish_time = {}        # cell -> time it was put out (steam)

        self.burning[self.origin] = True
        self.fuel[self.origin] = max(self.fuel[self.origin], SOURCE_FUEL)

        self.ignition_age = 0.0
        self.vertical_spread_time = None   # first time fire changed floor
        self.exposure = np.zeros(shape)    # s of fully developed fire x severity
        self.floors_reached = {self.origin[0]}
        # Sprinklers.
        n_zones = len(self.zones)
        self.zone_heat = np.zeros(n_zones)
        self.zone_state = ["idle"] * n_zones      # idle / active / failed
        heads = [(h, k) for k, z in enumerate(self.zones) for h in z["heads"]]
        self.head_cells = [h for h, _ in heads]
        self.head_zone = np.array([k for _, k in heads], dtype=int)
        self.head_link = np.full(len(heads), AMBIENT_TEMP)
        self.head_open = np.zeros(len(heads), dtype=bool)
        self.head_xyz = np.array(self.head_cells, dtype=float).reshape(-1, 3)
        self.zone_control = np.ones(n_zones)       # 0..1 share of the fire the water controls
        self.overwhelm_logged = set()
        # Own stream (derived from the fire seed) so this draw does not shift
        # the shared random numbers used by the rest of the run.
        srng = np.random.default_rng([self._fire_seed, 101])
        self.shielded = (srng.random(self.open.shape) < SHIELDED_SHARE) & self.burnable
        self.wet = np.zeros(shape, dtype=bool)
        self.sprinkler_out = set()                # cells put out by sprinklers
        self.sprinkler_events = []
        self.sprinkler_activations = 0
        self.layer_temp = np.full(n_zones, AMBIENT_TEMP)
        self.peak_temp = np.full(n_zones, AMBIENT_TEMP)
        self.zone_hrr = np.zeros(n_zones)
        self.flashed = np.zeros(n_zones, dtype=bool)
        self.windows_broken = np.zeros(n_zones, dtype=bool)
        self.window_vent = np.zeros(self.open.shape, dtype=bool)
        self.window_events = []
        self.zone_q = np.zeros(n_zones)
        self.flashover_events = []
        self.flashover_count_logged = 0
        self.event = f"FIRE IGNITION - {getattr(self, 'origin_label', '')}"
        self._export()

    def reset(self):
        super().reset()
        self._seed()

    # -------------------------------------------------
    # UPDATE
    # -------------------------------------------------

    def update(self, dt):
        super().update(dt)
        self.ignition_age += dt

        steps = max(1, int(math.ceil(dt / MAX_SUBSTEP)))
        h = dt / steps
        for _ in range(steps):
            self._step_fire(h)
            self._step_smoke(h)
        self._step_compartments(dt)

        self._export()
        self._update_event()

    def _burning_neighbours(self):
        count = np.zeros(self.open.shape, dtype=np.int8)
        for dx, dy, adjacent in self._dirs:
            count += (self._shift(self.burning, dx, dy, False) & adjacent)
        return count

    def _involvement(self):
        """0..1 per cell: share of the 3x3 area around it that is burning,
        counted only where the area is fully involved (post-flashover)."""
        b = self.burning.astype(np.int8)
        area = np.zeros(b.shape, dtype=np.int8)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                area += self._shift(b, dx, dy, 0) if (dx or dy) else b
        return np.where(area >= FULLY_INVOLVED, area / 9.0, 0.0)

    def _vertical_ignition(self, dt):
        """Cells ignited from a fully involved area on the floor below/above."""
        if self.burning.shape[0] < 2:
            return np.zeros(self.burning.shape, dtype=bool)
        severity = max(0.0, self.intensity * self.spread_multiplier)
        involved = self._involvement() * self.vertical_burnable
        boost = np.where(self.window_vent, WINDOW_LEAPFROG, 1.0)
        self.exposure += involved * severity * boost * dt
        failed = (self.exposure >= BREAKTHROUGH) & (involved > 0)
        if not failed.any():
            return np.zeros(self.burning.shape, dtype=bool)
        source = np.where(failed, 1.0, 0.0)
        collapse = np.where(failed & (self.exposure >= DOWNWARD_BREAKTHROUGH), 1.0, 0.0)

        drive = np.zeros(self.burning.shape)
        drive[1:] += source[:-1]                         # from the floor below
        drive[:-1] += DOWNWARD_ROUTE * collapse[1:]      # debris from above
        rate = (VERTICAL_RATE * severity * drive * self.vertical_route
                * self.combustibility)
        target = (self.vertical_burnable & ~self.burning & ~self.burnt_mask
                  & (self.fuel > 0) & (rate > 0))
        if not target.any():
            return target
        probability = 1.0 - np.exp(-rate * dt)
        new = target & (self.rng.random(self.burning.shape) < probability)
        if new.any() and self.vertical_spread_time is None:
            self.vertical_spread_time = self.elapsed
        for f, x, y in zip(*np.nonzero(new)):
            self.floors_reached.add(int(f))
        return new

    def _step_fire(self, dt):
        env = self.env
        neighbours = self._burning_neighbours()

        # --- Ignition of unburnt cells next to flames ---
        candidates = (
            ~self.burning & ~self.burnt_mask & self.burnable
            & (neighbours > 0) & (self.fuel > 0)
        )
        rate = (
            SPREAD_RATE * self.intensity * self.spread_multiplier
            * self.combustibility * neighbours
        )
        if self.sprinklers_installed:
            self._step_sprinklers(dt)
            if self.wet.any():
                control = self.zone_control[np.maximum(self.zone, 0)]
                wet_factor = PREWET_FACTOR + (1.0 - PREWET_FACTOR) * (1.0 - control)
                rate = np.where(self.wet, rate * wet_factor, rate)
        if self.door_heat:
            self._step_doors(dt)
            rate = np.where(self.closed_door, 0.0, rate)
        probability = 1.0 - np.exp(-rate * dt)
        ignite = candidates & (self.rng.random(self.open.shape) < probability)
        ignite |= self._vertical_ignition(dt)
        if self.flashed.any():
            # Flashover: all remaining fuel in the room ignites within seconds.
            in_flashed = self.flashed[np.maximum(self.zone, 0)] & (self.zone >= 0)
            fresh = (~self.burning & ~self.burnt_mask & self.burnable & (self.fuel > 0)
                     & in_flashed & ~self.closed_door)
            if fresh.any():
                p = 1.0 - math.exp(-FLASHOVER_IGNITION * dt)
                ignite |= fresh & (self.rng.random(self.open.shape) < p)
        self.burning |= ignite

        # --- Heat damage to furniture next to flames (not yet burning) ---
        for f, x, y in zip(*np.nonzero(candidates)):
            cell = (int(f), int(x), int(y))
            if cell in env.furniture:
                env.damage_furniture(
                    cell,
                    RADIANT_FURNITURE_DAMAGE * int(neighbours[f, x, y]) * dt
                )

        # --- Burning cells consume fuel and damage their furniture ---
        max_health = getattr(env, "furniture_max_health", {})
        for f, x, y in zip(*np.nonzero(self.burning)):
            cell = (int(f), int(x), int(y))
            if cell in env.furniture:
                env.ignite_furniture(cell)
                # Damage rate chosen so the item is destroyed as its fuel runs out.
                burn_time = FURNITURE_FUEL_PER_HEALTH * max_health.get(cell, 80.0)
                env.damage_furniture(
                    cell, max_health.get(cell, 80.0) / max(1.0, burn_time) * dt
                )

        self.fuel[self.burning] -= dt
        out = self.burning & (self.fuel <= 0)
        if out.any():
            self.burning &= ~out
            self.burnt_mask |= out
            for f, x, y in zip(*np.nonzero(out)):
                cell = (int(f), int(x), int(y))
                if cell in env.furniture:
                    env.damage_furniture(cell, 1e9)   # ensure destroyed

    def _build_smoke_weights(self):
        self._dirs = []
        self._smoke_weights = []
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbour_open = self._shift(self.open, dx, dy, False)
            adjacent = self.open & neighbour_open
            self._dirs.append((dx, dy, adjacent))
            through_door = self.stair_door | self._shift(self.stair_door, dx, dy, False)
            weight = np.where(through_door, STAIR_DOOR_FACTOR, 1.0) * adjacent
            through_closed = self.closed_door | self._shift(self.closed_door, dx, dy, False)
            weight = np.where(through_closed, weight * CLOSED_DOOR_FACTOR, weight)
            self._smoke_weights.append(weight)

    def close_door(self, cell):
        """A room door closed by someone sheltering behind it."""
        if not self.closed_door[cell] and not self.burning[cell]:
            self.closed_door[cell] = True
            self.door_heat[cell] = 0.0
            self._build_smoke_weights()

    def _step_doors(self, dt):
        """Closed doors next to the fire heat up and finally burn through."""
        opened = False
        for cell in list(self.door_heat):
            f, x, y = cell
            near = any(self.burning[f, x + dx, y + dy]
                       for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                       if 0 <= x + dx < self.burning.shape[1] and 0 <= y + dy < self.burning.shape[2])
            if near:
                self.door_heat[cell] += dt * self.intensity
                if self.door_heat[cell] >= DOOR_BURN_THROUGH:
                    self.closed_door[cell] = False
                    del self.door_heat[cell]
                    opened = True
        if opened:
            self._build_smoke_weights()

    def _step_sprinklers(self, dt):
        """Head links heating up, heads opening, water on the fire."""
        n_heads = len(self.head_cells)
        if n_heads == 0:
            return
        idle = ~self.head_open
        burning = np.argwhere(self.burning)
        if burning.size and idle.any():
            q_zone = self.zone_q if hasattr(self, "zone_q") else np.zeros(len(self.zones))
            for f in np.unique(burning[:, 0]):
                fire_f = burning[burning[:, 0] == f][:, 1:].astype(float)
                heads_f = np.nonzero(idle & (self.head_xyz[:, 0] == f))[0]
                if not heads_f.size:
                    continue
                d = np.sqrt(((self.head_xyz[heads_f, None, 1:] - fire_f[None, :, :]) ** 2).sum(-1))
                nearest = d.argmin(1)
                r = np.maximum(d[np.arange(len(heads_f)), nearest] * DOOR_CELL_WIDTH, 0.1)   # m
                fz = self.zone[f, fire_f[nearest, 0].astype(int), fire_f[nearest, 1].astype(int)]
                q = np.maximum(q_zone[np.maximum(fz, 0)], HRR_PER_CELL * self.intensity)
                same = fz == self.head_zone[heads_f]          # walls stop the ceiling jet
                H = CEILING_HEIGHT
                dT_jet, u = alpert_ceiling_jet(q, H, r)
                layer = self.layer_temp[self.head_zone[heads_f]]
                t_gas = np.maximum(layer, np.where(same, AMBIENT_TEMP + dT_jet, AMBIENT_TEMP))
                u = np.where(same, u, 0.3)
                link = self.head_link[heads_f]
                link += np.sqrt(u) / SPRINKLER_RTI * np.maximum(t_gas - link, 0.0) * dt
                self.head_link[heads_f] = link
        elif idle.any():
            # No flames: the links still follow the hot layer (if any).
            layer = self.layer_temp[self.head_zone]
            self.head_link += np.sqrt(0.3) / SPRINKLER_RTI * np.maximum(layer - self.head_link, 0) * dt

        newly = idle & (self.head_link >= SPRINKLER_LINK_TEMP)
        for i in np.nonzero(newly)[0]:
            k = int(self.head_zone[i])
            z = self.zones[k]
            label = z["name"] if z["name"] != "corridor" else "corridor"
            floor = self.FLOOR_NAMES[z["floor"]] if z["floor"] < len(self.FLOOR_NAMES) \
                else f"FLOOR {z['floor'] + 1}"
            if self.zone_state[k] == "idle":
                if self._py_rng.random() < SPRINKLER_RELIABILITY:
                    self.zone_state[k] = "active"
                    self.sprinkler_activations += 1
                    self.sprinkler_events.append(
                        f"SPRINKLERS ACTIVATED - {floor.title()}, {label} "
                        f"(fire about {self.zone_q[k] / 1000:.1f} MW)")
                else:
                    self.zone_state[k] = "failed"
                    self.sprinkler_events.append(
                        f"Sprinklers FAILED to operate - {floor.title()}, {label}")
            self.head_open[i] = True
            if self.zone_state[k] == "active":
                f, x, y = self.head_cells[i]
                F, W, Hh = self.open.shape
                x0, x1 = max(0, x - HEAD_WET_RADIUS), min(W, x + HEAD_WET_RADIUS + 1)
                y0, y1 = max(0, y - HEAD_WET_RADIUS), min(Hh, y + HEAD_WET_RADIUS + 1)
                self.wet[f, x0:x1, y0:y1] |= self.zone[f, x0:x1, y0:y1] == k

        # How much of each room fire the open, working heads can control.
        spraying = self.head_open & np.array([self.zone_state[k] == "active" for k in self.head_zone])
        total = int(spraying.sum())
        if total == 0:
            return
        supply = min(1.0, DESIGN_HEADS / total)          # pressure drops with too many heads
        per_zone = np.bincount(self.head_zone[spraying], minlength=len(self.zones)) * supply
        demand = np.maximum(self.zone_q, 1.0)
        enough_water = np.minimum(1.0, per_zone * HEAD_CAPACITY_KW / demand)
        density = min(1.0, DESIGN_HRRPUA / (FUEL_HRRPUA * self.intensity))
        reaches_fuel = 1.0 / (1.0 + self.zone_q / PLUME_DRIFT_KW)
        self.zone_control = enough_water * density * reaches_fuel
        self.zone_control[per_zone == 0] = 0.0
        for k in np.nonzero((per_zone > 0) & (self.zone_control < 0.5) & (self.zone_q > 1000))[0]:
            if k not in self.overwhelm_logged:
                self.overwhelm_logged.add(int(k))
                z = self.zones[k]
                self.sprinkler_events.append(
                    f"Sprinklers OVERWHELMED - {z['name']}, floor {z['floor'] + 1}: the fire "
                    f"({self.zone_q[k] / 1000:.1f} MW) is too big for the water reaching it")

        hit = self.burning & self.wet
        if hit.any():
            control = self.zone_control[np.maximum(self.zone, 0)]
            water = np.where(self.shielded, SHIELDED_WATER, 1.0) * control
            p = 1.0 - np.exp(-SPRINKLER_RATE * water * dt)
            out = hit & (self.rng.random(self.open.shape) < p)
            for f, x, y in zip(*np.nonzero(out)):
                cell = (int(f), int(x), int(y))
                self.burning[cell] = False
                self.burnt_mask[cell] = True
                self.fuel[cell] = 0.0
                self.sprinkler_out.add(cell)
                self.extinguish_time[cell] = self.elapsed

    def sprinkler_overwhelmed(self):
        """Rooms where water reaches the fire but cannot control it."""
        return [k for k, st in enumerate(self.zone_state)
                if st == "active" and self.zone_control[k] < 0.5 and self.zone_q[k] > 0]

    @property
    def sprinkler_heads(self):
        """Heads that are open and spraying."""
        return [self.head_cells[i] for i in np.nonzero(self.head_open)[0]
                if self.zone_state[self.head_zone[i]] == "active"]

    @property
    def all_sprinkler_heads(self):
        return list(self.head_cells) if self.sprinklers_installed else []

    def _step_smoke(self, dt):
        s = self.smoke_field

        # Production in burning cells (less where sprinklers are spraying).
        produce = SMOKE_YIELD * self.intensity * self.smoke_multiplier * dt
        if self.sprinklers_installed and self.wet.any():
            s += np.where(self.burning, np.where(self.wet, produce * SPRINKLER_SMOKE_FACTOR,
                                                 produce), 0.0)
        else:
            s[self.burning] += produce

        # Horizontal diffusion between adjacent open cells (conservative).
        delta = np.zeros_like(s)
        for (dx, dy, _), weight in zip(self._dirs, self._smoke_weights):
            neighbour = self._shift(s, dx, dy, 0.0)
            delta += weight * (neighbour - s)
        s += SMOKE_DIFFUSION * dt * delta

        # Buoyant vertical transport through stair cores (conservative).
        if s.shape[0] > 1:
            lower = s[:-1]
            upper = s[1:]
            up = np.where(self.vertical[:-1], SMOKE_RISE_RATE * dt * lower, 0.0)
            down = np.where(self.vertical[:-1], SMOKE_SINK_RATE * dt * upper, 0.0)
            s[:-1] += down - up
            s[1:] += up - down

        # Losses: envelope leakage and venting at open exits.
        s *= (1.0 - SMOKE_LEAKAGE * dt)
        s[self.exit_mask] *= max(0.0, 1.0 - EXIT_VENTING * dt)
        if self.window_vent.any():
            s[self.window_vent] *= max(0.0, 1.0 - WINDOW_VENTING * dt)

        np.maximum(s, 0.0, out=s)
        s[~self.open] = 0.0

    # -------------------------------------------------
    # OUTPUTS
    # -------------------------------------------------

    def _export(self):
        self.fire = {
            (int(f), int(x), int(y)) for f, x, y in zip(*np.nonzero(self.burning))
        }
        self.burnt = {
            (int(f), int(x), int(y)) for f, x, y in zip(*np.nonzero(self.burnt_mask))
        }
        # The field stores smoke quantity; occupants and the renderer use
        # the concentration, capped at 1.0 (= dense smoke).
        idx = np.nonzero(self.smoke_field > SMOKE_MIN)
        values = np.minimum(self.smoke_field[idx], 1.0)
        self.smoke = {
            (int(f), int(x), int(y)): float(v)
            for f, x, y, v in zip(*idx, values)
        }

    def _update_event(self):
        burning = len(self.fire)
        if self.extinguished and burning == 0:
            self.event = "FIRE EXTINGUISHED BY FIREFIGHTERS"
            return
        if self.sprinkler_out and burning == 0:
            self.event = "FIRE PUT OUT BY SPRINKLERS"
            return
        if self.ignition_age < 5:
            self.event = f"FIRE IGNITION - {self.origin_label}"
        elif burning == 0:
            self.event = "FIRE BURNED OUT - SMOKE REMAINS"
        elif burning < 25:
            self.event = f"FIRE DEVELOPING - {burning} CELLS BURNING"
        else:
            self.event = f"FIRE SPREADING - {burning} CELLS BURNING - EVACUATE"
        floors = sorted({c[0] for c in self.fire})
        if len(floors) > 1 or (floors and floors[0] != self.origin[0]):
            names = ", ".join(self.FLOOR_NAMES[f] if f < len(self.FLOOR_NAMES)
                              else f"FLOOR {f + 1}" for f in floors)
            self.event = f"FIRE ON {len(floors)} FLOORS ({names}) - {burning} CELLS BURNING"

    def suppress(self, cell):
        """
        Extinguish one burning cell (used by firefighters).

        The cell keeps its charred state and cannot re-ignite, because
        firefighters soak the remaining fuel (modelling assumption).
        Returns True if the cell was burning.
        """
        if not self.burning[cell]:
            return False
        self.burning[cell] = False
        self.burnt_mask[cell] = True
        self.fuel[cell] = 0.0
        self.extinguished.add(tuple(int(v) for v in cell))
        self.extinguish_time[tuple(int(v) for v in cell)] = self.elapsed
        self.fire.discard(tuple(int(v) for v in cell))
        self.burnt.add(tuple(int(v) for v in cell))
        return True

    def heat_at(self, cell):
        """Number of burning cells adjacent to cell (0-4), for agents/renderer."""
        f, x, y = cell
        return sum(
            1 for n in ((f, x + 1, y), (f, x - 1, y), (f, x, y + 1), (f, x, y - 1))
            if n in self.fire
        )

    def smoke_at(self, cell):
        return self.smoke.get(cell, 0.0)

    def cost_at(self, cell):
        if cell in self.fire:
            return 100.0

        concentration = self.smoke.get(cell, 0.0)

        return concentration * 32.0