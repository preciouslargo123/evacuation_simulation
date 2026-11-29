from collections import deque

from config import GRID_WIDTH, GRID_HEIGHT


# -------------------------------------------------
# FURNITURE MODEL PARAMETERS
# -------------------------------------------------
# health:          durability points before the item is destroyed
# blocks:          True if an intact item prevents walking through its cell
# combustibility:  relative ignition likelihood (0..1) used by the fire model
#
# These are relative modelling assumptions for an educational simulation,
# not measured material properties.
FURNITURE_TYPES = {
    "desk":             {"health": 100, "blocks": True,  "combustibility": 0.30},
    "reception_desk":   {"health": 130, "blocks": True,  "combustibility": 0.30},
    "chair":            {"health": 40,  "blocks": False, "combustibility": 0.25},
    "table":            {"health": 90,  "blocks": True,  "combustibility": 0.30},
    "conference_table": {"health": 140, "blocks": True,  "combustibility": 0.30},
    "cabinet":          {"health": 120, "blocks": True,  "combustibility": 0.20},
    "bookshelf":        {"health": 110, "blocks": True,  "combustibility": 0.40},
    "sofa":             {"health": 80,  "blocks": True,  "combustibility": 0.45},
    "printer":          {"health": 60,  "blocks": True,  "combustibility": 0.15},
}

# Health fraction above which an item is still considered "intact".
INTACT_THRESHOLD = 0.60


class Building:
    """
    Three-storey office building.

    Coordinates are always (floor, x, y).

    Vertical movement is only possible through two stair cores. Each core
    contains straight stair flights that occupy real grid cells, so an
    occupant walks along the flight instead of jumping between floors.

    Stair core layout (seen from above, 6 x 4 cells inside its walls):

        x:  sx   sx+1 .. sx+4   sx+5
            W    flight lane A  E      rows ya, ya+1
            W    flight lane B  E      rows ya+2, ya+3

        W = west landing column, E = east landing column.

        Floor 0: lane A climbs westward  (floor 0 -> west landing floor 1)
        Floor 1: lane B climbs eastward  (floor 1 -> east landing floor 2)

    Above a flight there is an opening (void) in the next floor slab.
    Below a flight there is solid stair structure.
    """

    def __init__(self, blocked=None):
        self.width = GRID_WIDTH
        self.height = GRID_HEIGHT
        self.floors = 3

        # All building coordinates use (floor, x, y).
        self.walls = set()
        self.blocked_dynamic = set()
        # Earthquake damage (filled by hazards/earthquake.py)
        self.jammed = set()
        self.collapsed = set()
        self.debris_blocked = set()
        self.rescuer_pass = False

        # Stair geometry
        self.staircases = set()       # every walkable stair-core cell
        self.landings = set()         # level landing cells
        self.stair_flights = set()    # sloped flight cells
        self.stair_solid = set()      # structure under a flight (also in walls)
        self.voids = set()            # slab openings above a flight
        self.stair_links = {}         # explicit stair connectivity graph
        self.stair_elevation = {}     # flight cell -> height fraction 0..1
        self.stair_cores = []

        # Rooms and doors (used for labels, spawning and the report)
        self.rooms = {}
        self.doors = set()

        # Furniture
        self.furniture = {}           # cell -> kind (kept for renderer/fire)
        self.furniture_health = {}
        self.furniture_max_health = {}
        self.furniture_state = {}     # intact / damaged / burning / destroyed
        self._furniture_blocking = set()

        # Ground-floor exits on the left and right facades.
        self.exits = [
            (0, 0, y) for y in (11, 12)
        ] + [
            (0, self.width - 1, y) for y in (11, 12)
        ]
        self.exit_set = set(self.exits)

        self._build_layout()

        # Lift bank: two lift doors in the north corridor wall on every
        # floor, with a small waiting area (lobby) in front of them. The
        # lifts are recalled to the ground floor when the alarm sounds
        # (fire service recall) and cannot be used for evacuation.
        self.elevators = []
        for floor in range(self.floors):
            doors = [(floor, 14, 10), (floor, 15, 10)]
            lobby = [(floor, 14, 11), (floor, 15, 11)]
            if all(d in self.walls for d in doors) and all(
                    c not in self.walls for c in lobby):
                self.elevators.append({"floor": floor, "doors": doors, "lobby": lobby})

        # Scenario blockages (unavailable exits or stair cores).
        self.blocked = []
        self.apply_blockages(blocked or [])

    # -------------------------------------------------
    # LAYOUT CONSTRUCTION
    # -------------------------------------------------

    def _wall_line_h(self, floor, y, x0, x1, gaps=()):
        for x in range(x0, x1 + 1):
            if x not in gaps:
                self.walls.add((floor, x, y))

    def _wall_line_v(self, floor, x, y0, y1, gaps=()):
        for y in range(y0, y1 + 1):
            if y not in gaps:
                self.walls.add((floor, x, y))

    def _door(self, floor, x, y):
        self.walls.discard((floor, x, y))
        self.doors.add((floor, x, y))

    def _room(self, floor, name, x0, y0, x1, y1):
        self.rooms[(floor, name)] = (x0, y0, x1, y1)

    def _build_layout(self):
        W, H = self.width, self.height

        for floor in range(self.floors):
            # Outer shell.
            self._wall_line_h(floor, 0, 0, W - 1)
            self._wall_line_h(floor, H - 1, 0, W - 1)
            self._wall_line_v(floor, 0, 0, H - 1)
            self._wall_line_v(floor, W - 1, 0, H - 1)

            # Main east-west corridor occupies y = 11..12 on every floor.
            # North wing wall (y = 10) and south wing wall (y = 13).
            self._wall_line_h(floor, 10, 1, W - 2)
            self._wall_line_h(floor, 13, 1, W - 2)

            # South wing partitions shared by every floor:
            # west core / west service room | central wing | east core / east service room
            self._wall_line_v(floor, 7, 13, H - 2)
            self._wall_line_v(floor, 22, 13, H - 2)
            self._wall_line_h(floor, 18, 1, 6)
            self._wall_line_h(floor, 18, 23, W - 2)

            # Service rooms below the stair cores.
            self._door(floor, 7, 20)
            self._door(floor, 22, 21)

            # Floor-specific rooms.
            if floor == 0:
                self._layout_ground(floor)
            elif floor == 1:
                self._layout_first(floor)
            else:
                self._layout_second(floor)

        # Stair cores (west and east), entered from the corridor.
        self._build_stair_core(sx=1, ya=14, name="West stair")
        self._build_stair_core(sx=23, ya=14, name="East stair")

        # Ground-floor exit cells must be open.
        for cell in self.exits:
            self.walls.discard(cell)

        self._build_furniture()

    # Ground floor: reception, cafeteria, lobby -----------------------
    def _layout_ground(self, f):
        self._wall_line_v(f, 8, 1, 9)
        self._wall_line_v(f, 22, 1, 9)
        for x in (4, 12, 13, 18, 19, 25):
            self._door(f, x, 10)
        for x in (11, 12, 17, 18):
            self._door(f, x, 13)

        self._room(f, "Security Office", 1, 1, 7, 9)
        self._room(f, "Cafeteria", 9, 1, 21, 9)
        self._room(f, "Facilities Office", 23, 1, 28, 9)
        self._room(f, "Main Lobby", 8, 14, 21, 22)
        self._room(f, "Restrooms", 1, 19, 6, 22)
        self._room(f, "Storage", 23, 19, 28, 22)

    # First floor: open-plan workspace, meeting and training rooms -----
    def _layout_first(self, f):
        self._wall_line_v(f, 8, 1, 9)
        self._wall_line_v(f, 22, 1, 9)
        self._wall_line_v(f, 15, 14, 22)
        for x in (4, 12, 17, 25):
            self._door(f, x, 10)
        for x in (11, 18):
            self._door(f, x, 13)

        self._room(f, "Manager Office", 1, 1, 7, 9)
        self._room(f, "Open Workspace", 9, 1, 21, 9)
        self._room(f, "HR Office", 23, 1, 28, 9)
        self._room(f, "Meeting Room", 8, 14, 14, 22)
        self._room(f, "Training Room", 16, 14, 21, 22)
        self._room(f, "Kitchenette", 1, 19, 6, 22)
        self._room(f, "Print Room", 23, 19, 28, 22)

    # Second floor: private offices, pantry (fire origin), boardroom ---
    def _layout_second(self, f):
        self._wall_line_v(f, 8, 1, 9)
        self._wall_line_v(f, 15, 1, 9)
        self._wall_line_v(f, 22, 1, 9)
        self._wall_line_v(f, 15, 14, 22)
        for x in (4, 11, 18, 25):
            self._door(f, x, 10)
        for x in (11, 18):
            self._door(f, x, 13)

        self._room(f, "Director Office", 1, 1, 7, 9)
        self._room(f, "Pantry & Copy Room", 9, 1, 14, 9)
        self._room(f, "Finance Office", 16, 1, 21, 9)
        self._room(f, "IT Office", 23, 1, 28, 9)
        self._room(f, "Boardroom", 8, 14, 14, 22)
        self._room(f, "Open Office", 16, 14, 21, 22)
        self._room(f, "Archive", 1, 19, 6, 22)
        self._room(f, "Server Room", 23, 19, 28, 22)

    # Stair core --------------------------------------------------------
    def _link(self, a, b):
        self.stair_links.setdefault(a, set()).add(b)
        self.stair_links.setdefault(b, set()).add(a)

    def _build_stair_core(self, sx, ya, name):
        west_x = sx
        east_x = sx + 5
        flight_xs = range(sx + 1, sx + 5)          # 4 cells long
        lane_a = (ya, ya + 1)                       # 2 cells wide
        lane_b = (ya + 2, ya + 3)
        n = len(flight_xs)

        core = {
            "name": name, "sx": sx, "ya": ya,
            "west_x": west_x, "east_x": east_x,
            "lane_a": lane_a, "lane_b": lane_b,
        }
        self.stair_cores.append(core)

        for f in range(self.floors):
            self._room(f, name, west_x, ya, east_x, ya + 3)

        # Landings exist on every floor, with a door to the corridor.
        for f in range(self.floors):
            for y in lane_a + lane_b:
                for x in (west_x, east_x):
                    self.walls.discard((f, x, y))
                    self.landings.add((f, x, y))
            self._door(f, west_x, 13)
            self._door(f, east_x, 13)

        # Flight 0 -> 1 in lane A: low end east, high end west.
        # Flight 1 -> 2 in lane B: low end west, high end east.
        flights = [
            (0, lane_a, list(reversed(flight_xs)), east_x, west_x),
            (1, lane_b, list(flight_xs),           west_x, east_x),
        ]

        for f, lane, xs_low_to_high, low_landing_x, high_landing_x in flights:
            for y in lane:
                previous = (f, low_landing_x, y)
                for i, x in enumerate(xs_low_to_high):
                    cell = (f, x, y)
                    self.walls.discard(cell)
                    self.stair_flights.add(cell)
                    self.stair_elevation[cell] = (i + 0.5) / n
                    self._link(previous, cell)
                    previous = cell
                # High end connects to the landing on the floor above.
                self._link(previous, (f + 1, high_landing_x, y))

            # Occupants can side-step between the two rows of one flight.
            for x in xs_low_to_high:
                self._link((f, x, lane[0]), (f, x, lane[1]))

            # Opening in the slab above this flight.
            for y in lane:
                for x in xs_low_to_high:
                    above = (f + 1, x, y)
                    self.walls.discard(above)
                    self.voids.add(above)

        # Remaining flight-area cells are solid stair structure
        # (under a flight, or unused on the top floor).
        for f in range(self.floors):
            for y in lane_a + lane_b:
                for x in flight_xs:
                    cell = (f, x, y)
                    if cell not in self.stair_flights and cell not in self.voids:
                        self.stair_solid.add(cell)
                        # Stored as walls so the current renderer shows
                        # them as solid blocks.
                        self.walls.add(cell)

        self.staircases |= self.landings | self.stair_flights

    # -------------------------------------------------
    # SCENARIO BLOCKAGES
    # -------------------------------------------------

    BLOCKABLE = ("west_exit", "east_exit", "west_stair", "east_stair")

    def apply_blockages(self, names):
        """
        Make exits or stair cores unavailable (e.g. locked or obstructed).

        A blocked exit becomes a wall. A blocked stair core has its
        corridor doors closed on every floor, so nobody (and no smoke)
        can enter it. Blocking both exits or both stairs is refused,
        because it would disconnect occupants from every exit.
        """
        names = [n for n in names if n in self.BLOCKABLE]
        if {"west_exit", "east_exit"} <= set(names):
            raise ValueError("Cannot block both exits")
        if {"west_stair", "east_stair"} <= set(names):
            raise ValueError("Cannot block both stair cores")

        for name in names:
            side, kind = name.split("_")
            if kind == "exit":
                x = 0 if side == "west" else self.width - 1
                for cell in [e for e in self.exits if e[1] == x]:
                    self.exits.remove(cell)
                    self.walls.add(cell)
                self.exit_set = set(self.exits)
            else:
                core = self.stair_cores[0 if side == "west" else 1]
                for f in range(self.floors):
                    for x in (core["west_x"], core["east_x"]):
                        door = (f, x, 13)
                        self.doors.discard(door)
                        self.walls.add(door)
            self.blocked.append(name)

    # -------------------------------------------------
    # FURNITURE
    # -------------------------------------------------

    def _furniture_plan(self, f):
        """Return [((x, y), kind), ...] for one floor."""
        items = []

        def put(kind, *cells):
            for c in cells:
                items.append((c, kind))

        def desk_pod(x, y):
            """2x2 desk block with chairs on the north and south sides."""
            put("desk", (x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1))
            put("chair", (x, y - 1), (x + 1, y - 1),
                (x, y + 2), (x + 1, y + 2))

        if f == 0:
            # Security office
            put("desk", (3, 3), (4, 3))
            put("chair", (3, 4), (4, 4))
            put("cabinet", (6, 1), (7, 1))
            # Cafeteria: serving counter and dining tables
            put("cabinet", (9, 1), (10, 1), (11, 1), (12, 1))
            for tx in (11, 15, 19):
                for ty in (4, 7):
                    put("table", (tx, ty), (tx + 1, ty))
                    put("chair", (tx, ty - 1), (tx + 1, ty - 1),
                        (tx, ty + 1), (tx + 1, ty + 1))
            # Facilities office
            put("desk", (25, 3), (26, 3))
            put("chair", (25, 4), (26, 4))
            put("bookshelf", (28, 1), (28, 2), (28, 3))
            # Lobby: reception desk, waiting sofas
            put("reception_desk", (13, 18), (14, 18), (15, 18), (16, 18))
            put("chair", (14, 19), (15, 19))
            put("sofa", (9, 20), (9, 21), (20, 20), (20, 21))
            put("table", (10, 15), (19, 15))
            # Restrooms / storage
            put("cabinet", (2, 22), (3, 22))
            put("cabinet", (24, 22), (25, 22), (26, 22), (28, 19), (28, 20))

        elif f == 1:
            # Manager office
            put("desk", (3, 4), (4, 4))
            put("chair", (3, 5), (4, 5))
            put("bookshelf", (1, 1), (1, 2))
            put("sofa", (6, 8), (7, 8))
            # Open workspace: three desk pods + a front desk row
            for px in (10, 14, 18):
                desk_pod(px, 3)
                put("desk", (px, 7), (px + 1, 7))
                put("chair", (px, 8), (px + 1, 8))
            # HR office
            put("desk", (25, 3), (26, 3))
            put("chair", (25, 4), (26, 4))
            put("cabinet", (28, 1), (28, 2))
            # Meeting room
            put("conference_table", (10, 17), (11, 17), (12, 17),
                (10, 18), (11, 18), (12, 18))
            put("chair", (9, 17), (9, 18), (13, 17), (13, 18),
                (10, 16), (11, 16), (12, 16), (10, 19), (11, 19), (12, 19))
            # Training room: two rows of tables facing south
            put("table", (17, 16), (18, 16), (19, 16), (20, 16))
            put("chair", (17, 17), (18, 17), (19, 17), (20, 17))
            put("table", (17, 19), (18, 19), (19, 19), (20, 19))
            put("chair", (17, 20), (18, 20), (19, 20), (20, 20))
            # Kitchenette / print room
            put("cabinet", (1, 22), (2, 22), (3, 22))
            put("table", (4, 20))
            put("printer", (27, 22), (28, 22))
            put("cabinet", (24, 22))

        else:
            # Director office
            put("desk", (3, 3), (4, 3))
            put("chair", (3, 4), (4, 4))
            put("bookshelf", (1, 1), (2, 1), (3, 1))
            put("sofa", (6, 7), (6, 8))
            # Pantry & copy room (fire origin is (2, 14, 5))
            put("cabinet", (9, 1), (10, 1), (11, 1))
            put("printer", (13, 1))
            put("table", (10, 5), (11, 5))
            put("chair", (10, 4), (11, 4), (10, 6), (11, 6))
            # Finance office
            put("desk", (18, 3), (19, 3))
            put("chair", (18, 4), (19, 4))
            put("bookshelf", (21, 1), (21, 2), (21, 3))
            put("sofa", (17, 8), (18, 8))
            # IT office
            put("desk", (24, 3), (25, 3), (24, 6), (25, 6))
            put("chair", (24, 4), (25, 4), (24, 7), (25, 7))
            put("cabinet", (28, 1), (28, 2))
            # Boardroom
            put("conference_table", (10, 17), (11, 17), (12, 17),
                (10, 18), (11, 18), (12, 18))
            put("chair", (9, 17), (9, 18), (13, 17), (13, 18),
                (10, 16), (11, 16), (12, 16), (10, 19), (11, 19), (12, 19))
            # Open office
            desk_pod(17, 16)
            put("desk", (17, 20), (18, 20))
            put("chair", (17, 21), (18, 21))
            # Archive / server room
            put("bookshelf", (1, 22), (2, 22), (3, 22), (4, 22))
            put("cabinet", (24, 22), (25, 22), (26, 22), (27, 22))

        return items

    def _build_furniture(self):
        for floor in range(self.floors):
            for (x, y), kind in self._furniture_plan(floor):
                cell = (floor, x, y)
                if (
                    cell in self.walls
                    or cell in self.staircases
                    or cell in self.voids
                    or cell in self.doors
                    or cell in self.exit_set
                ):
                    continue
                spec = FURNITURE_TYPES[kind]
                self.furniture[cell] = kind
                self.furniture_health[cell] = float(spec["health"])
                self.furniture_max_health[cell] = float(spec["health"])
                self.furniture_state[cell] = "intact"
                if spec["blocks"]:
                    self._furniture_blocking.add(cell)

    # -------------------------------------------------
    # FURNITURE DAMAGE API (used by the fire model)
    # -------------------------------------------------

    def furniture_combustibility(self, cell):
        kind = self.furniture.get(cell)
        if kind is None or self.furniture_state.get(cell) == "destroyed":
            return 0.0
        return FURNITURE_TYPES[kind]["combustibility"]

    def ignite_furniture(self, cell):
        """Mark an item as burning. Returns True if it was ignited."""
        if cell not in self.furniture:
            return False
        if self.furniture_state[cell] in ("burning", "destroyed"):
            return False
        self.furniture_state[cell] = "burning"
        return True

    def damage_furniture(self, cell, amount):
        """
        Reduce an item's health and update its state.

        Intact -> Damaged -> (Burning, if ignited) -> Destroyed.
        A destroyed item no longer blocks movement.
        Returns the new state, or None if there is no furniture at cell.
        """
        if cell not in self.furniture:
            return None

        state = self.furniture_state[cell]
        if state == "destroyed":
            return state

        health = max(0.0, self.furniture_health[cell] - max(0.0, amount))
        self.furniture_health[cell] = health

        if health <= 0.0:
            self.furniture_state[cell] = "destroyed"
            self._furniture_blocking.discard(cell)
        elif state != "burning":
            fraction = health / self.furniture_max_health[cell]
            self.furniture_state[cell] = (
                "intact" if fraction > INTACT_THRESHOLD else "damaged"
            )

        return self.furniture_state[cell]

    # -------------------------------------------------
    # QUERIES
    # -------------------------------------------------

    @staticmethod
    def _as_cell(cell):
        if len(cell) == 2:
            return (0, int(cell[0]), int(cell[1]))
        return (int(cell[0]), int(cell[1]), int(cell[2]))

    def in_bounds(self, cell):
        floor, x, y = self._as_cell(cell)
        return (
            0 <= floor < self.floors
            and 0 <= x < self.width
            and 0 <= y < self.height
        )

    def is_open(self, cell):
        """True if air can occupy the cell (no wall). Used by hazards."""
        cell = self._as_cell(cell)
        return self.in_bounds(cell) and cell not in self.walls

    def is_walkable(self, cell):
        cell = self._as_cell(cell)
        if not (
            self.in_bounds(cell)
            and cell not in self.walls
            and cell not in self.voids
            and cell not in self.blocked_dynamic
            and cell not in self._furniture_blocking
        ):
            return False
        # Earthquake damage: a destroyed stair flight is never passable; a
        # jammed door or debris blocks occupants, but rescuers (rescuer_pass)
        # plan through it and force / clear it when they get there.
        if cell in self.collapsed:
            return False
        if not self.rescuer_pass and (cell in self.jammed or cell in self.debris_blocked):
            return False
        return True

    def is_stair(self, cell):
        return self._as_cell(cell) in self.stair_flights

    def elevation(self, cell):
        """Vertical position in floors, e.g. 0.625 = 5/8 up flight 0->1."""
        cell = self._as_cell(cell)
        return cell[0] + self.stair_elevation.get(cell, 0.0)

    def neighbors(self, cell):
        """
        Walkable neighbours.

        Ordinary cells: 4-neighbour moves on the same floor, but never
        sideways onto a stair flight (a flight can only be entered from
        its landing end).
        Stair flight cells: only along the explicit stair link graph.
        """
        cell = self._as_cell(cell)
        floor, x, y = cell

        if cell in self.stair_flights:
            candidates = list(self.stair_links.get(cell, ()))
        else:
            candidates = [
                c for c in (
                    (floor, x + 1, y),
                    (floor, x - 1, y),
                    (floor, x, y + 1),
                    (floor, x, y - 1),
                )
                if c not in self.stair_flights
            ]
            candidates.extend(self.stair_links.get(cell, ()))

        return [c for c in candidates if self.is_walkable(c)]

    def room_at(self, cell):
        floor, x, y = self._as_cell(cell)
        for (f, name), (x0, y0, x1, y1) in self.rooms.items():
            if f == floor and x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return None

    def random_spawn_cells(self):
        cells = []

        for floor in range(self.floors):
            for y in range(1, self.height - 1):
                for x in range(1, self.width - 1):
                    cell = (floor, x, y)

                    if (
                        self.is_walkable(cell)
                        and cell not in self.exit_set
                        and cell not in self.staircases
                        and cell not in self.furniture
                        and cell not in self.doors
                    ):
                        cells.append(cell)

        return cells

    # -------------------------------------------------
    # VERIFICATION
    # -------------------------------------------------

    def reachable_from_exits(self):
        """Breadth-first search over the walking graph, starting at exits."""
        seen = set(self.exits)
        queue = deque(self.exits)
        while queue:
            cell = queue.popleft()
            for nxt in self.neighbors(cell):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return seen

    def self_check(self):
        """Return a dict of structural checks used for model verification."""
        reachable = self.reachable_from_exits()
        spawn = self.random_spawn_cells()

        floor_change_ok = True
        for a, linked in self.stair_links.items():
            for b in linked:
                if a[0] != b[0]:
                    flight = a if a in self.stair_flights else b
                    landing = b if flight is a else a
                    if (
                        flight not in self.stair_flights
                        or landing not in self.landings
                        or abs(a[0] - b[0]) != 1
                    ):
                        floor_change_ok = False

        horizontal_floor_change = any(
            n[0] != c[0]
            for c in spawn
            for n in self.neighbors(c)
        )

        return {
            "spawn_cells": len(spawn),
            "spawn_per_floor": [
                sum(1 for c in spawn if c[0] == f) for f in range(self.floors)
            ],
            "unreachable_spawn_cells": [c for c in spawn if c not in reachable],
            "floors_reachable": sorted({c[0] for c in reachable}),
            "floor_changes_only_via_stair_flights": floor_change_ok,
            "ordinary_cells_change_floor": horizontal_floor_change,
            "stair_flight_cells": len(self.stair_flights),
            "furniture_items": len(self.furniture),
            "blocking_furniture": len(self._furniture_blocking),
            "rooms": len(self.rooms),
        }


if __name__ == "__main__":
    report = Building().self_check()
    for key, value in report.items():
        print(f"{key:40s} {value}")
    ok = (
        not report["unreachable_spawn_cells"]
        and report["floors_reachable"] == [0, 1, 2]
        and report["floor_changes_only_via_stair_flights"]
        and not report["ordinary_cells_change_floor"]
    )
    print("\nENVIRONMENT CHECK:", "PASS" if ok else "FAIL")