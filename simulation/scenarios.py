"""
Scenario presets and simulation settings.

A run is fully described by one settings dictionary. The dashboard,
the experiment runner and the verification script all build their
simulations from these presets, so every experiment is reproducible
from its settings plus a random seed.
"""

# -------------------------------------------------
# DEFAULT SETTINGS
# -------------------------------------------------
# hazard               "Fire", "Earthquake" or "Drill" (no hazard)
# agent_count          number of occupants
# walking_speed        multiplier on every occupant's walking speed
# hazard_intensity     fire strength: scales spread AND smoke production
# fire_spread          extra multiplier on fire spread speed only
# smoke_amount         extra multiplier on smoke production only
# fire_origin          key of FIRE_ORIGINS, or a (floor, x, y) cell
# alarm_delay          seconds before the alarm sounds (occupants with a
#                      direct smoke/fire cue react earlier)
# pre_movement_median  median reaction time after the alarm, seconds
# panic_sensitivity    multiplier on hazard-driven panic (0 = calm)
# blocked              list of: "west_exit", "east_exit",
#                      "west_stair", "east_stair"
# firefighters         number of firefighters dispatched (0 = no brigade)
# response_time        median seconds from alarm to fire-truck arrival
#                      (the model's time scale is compressed: real urban
#                      response is typically 5-8 min, but the simulated
#                      fire also develops faster than a real one)
# response_variability spread of the actual arrival time (0 = always on
#                      time; 0.3 = typically within about -25 % / +35 %)
# ambulances           number of ambulances dispatched (0 = none)
# ems_delay            median seconds between the first fire truck and the
#                      first ambulance (fire crews arrive first at a fire;
#                      the ambulance follows and stages near the scene)
# mobility_impaired    fraction of occupants with limited mobility
#                      (above ground they wait at a stair landing for help)
# elevator_users       fraction of upper-floor occupants who first walk to
#                      the lifts out of habit; the lifts are recalled to the
#                      ground floor on alarm (out of service), so they wait,
#                      give up and take the stairs
# fire_wardens         1 = one trained fire warden per floor sweeps the
#                      rooms and hurries people out; 0 = no wardens
# sprinklers           1 = automatic sprinklers in rooms and corridors;
#                      0 = no sprinklers
# trapped_room         None, or [room name, floor index, n] or
#                      [room name, floor index, [min, max]]: that many
#                      occupants start in that room (trapped presets)
# trapped_max          in every fire scenario, a random number of people
#                      from 0 to trapped_max start in rooms whose way out
#                      passes the fire (they may be cut off - or get out)
# ladder_truck         1 = an aerial ladder truck comes with the second
#                      fire truck and rescues people through windows
# groups               fraction of occupants who are in a group (family,
#                      friends, colleagues) of 2-4 people that gathers
#                      before leaving and keeps together on the way out
# power_failure        1 = night-time power failure: the building lights go
#                      out 30-90 s after the fire starts (wiring damaged);
#                      only battery emergency lights and exit signs stay on,
#                      and the lifts lose power
# ff_lift              1 = firefighters use a recalled lift with their key
#                      (Phase II) to reach upper floors when it is safe
# fire_wardens         wardens per floor (0-3); each sweeps part of the floor
# warden_absence       chance that a given warden is away that day
# doors_propped        share of the stair fire doors wedged open
# visitors             share of occupants who are visitors: they only know
#                      the main (west) entrance they came in by
# time_of_day          0 = working hours, 1 = lunchtime (half the people in
#                      the cafeteria), 2 = evening (a quarter of the people,
#                      wardens more often gone home)
# eq_peis              earthquake strength at the building, PHIVOLCS
#                      Earthquake Intensity Scale (PEIS) V-IX
# eq_duration          seconds of shaking of the main shock
# eq_aftershocks       1 = felt aftershocks follow (Bath's / Omori's laws)
# eq_fire              fire after the earthquake: 0 = never, 1 = HAZUS
#                      ignition chance, 2 = a fire always breaks out
# eq_warning           1 = earthquake early warning: the alarm sounds a few
#                      seconds before the strong shaking arrives
# eq_dch               share of occupants who drop, cover and hold during
#                      the shaking (the others freeze or try to run out)
# leave_bodies         1 = the deceased are left where they were found for
#                      the fire investigators; 0 = recovered to a screened
#                      holding area outside
DEFAULT_SETTINGS = {
    "hazard": "Fire",
    "agent_count": 45,
    "walking_speed": 1.0,
    "hazard_intensity": 1.0,
    "fire_spread": 1.0,
    "smoke_amount": 1.0,
    "fire_origin": "pantry",
    "alarm_delay": 0.0,
    "pre_movement_median": 20.0,
    "panic_sensitivity": 1.0,
    "blocked": [],
    "firefighters": 8,
    "response_time": 60.0,
    "response_variability": 0.3,
    "ambulances": 2,
    "ems_delay": 20.0,
    "mobility_impaired": 0.05,
    "elevator_users": 0.10,
    "fire_wardens": 1,
    "sprinklers": 0,
    "ladder_truck": 1,
    "trapped_room": None,
    "trapped_max": 2,
    "groups": 0.30,
    "power_failure": 0,
    "ff_lift": 1,
    "leave_bodies": 0,
    "warden_absence": 0.0,
    "doors_propped": 0.0,
    "visitors": 0.10,
    "time_of_day": 0,
    "eq_peis": 7,
    "eq_duration": 25.0,
    "eq_aftershocks": 1,
    "eq_fire": 1,
    "eq_dch": 1.0,
    "eq_warning": 0,
}

# Allowed ranges for the dashboard controls (min, max, step).
SETTING_RANGES = {
    "agent_count": (10, 100, 5),
    "walking_speed": (0.4, 2.0, 0.1),
    "hazard_intensity": (0.3, 2.5, 0.1),
    "fire_spread": (0.25, 3.0, 0.25),
    "smoke_amount": (0.25, 3.0, 0.25),
    "alarm_delay": (0.0, 120.0, 10.0),
    "pre_movement_median": (5.0, 60.0, 5.0),
    "panic_sensitivity": (0.0, 2.0, 0.25),
    "firefighters": (0, 12, 1),
    "response_time": (30.0, 600.0, 30.0),
    "response_variability": (0.0, 0.6, 0.05),
    "ambulances": (0, 3, 1),
    "ems_delay": (0.0, 120.0, 5.0),
    "mobility_impaired": (0.0, 0.20, 0.01),
    "elevator_users": (0.0, 0.40, 0.05),
    "fire_wardens": (0, 3, 1),
    "sprinklers": (0, 1, 1),
    "ladder_truck": (0, 1, 1),
    "trapped_max": (0, 6, 1),
    "groups": (0.0, 0.8, 0.05),
    "power_failure": (0, 1, 1),
    "ff_lift": (0, 1, 1),
    "leave_bodies": (0, 1, 1),
    "warden_absence": (0.0, 0.5, 0.05),
    "doors_propped": (0.0, 1.0, 0.05),
    "visitors": (0.0, 0.3, 0.05),
    "time_of_day": (0, 2, 1),
    "eq_peis": (5, 9, 1),
    "eq_duration": (10.0, 60.0, 5.0),
    "eq_aftershocks": (0, 1, 1),
    "eq_fire": (0, 2, 1),
    "eq_dch": (0.0, 1.0, 0.05),
    "eq_warning": (0, 1, 1),
}

# -------------------------------------------------
# FIRE ORIGINS  (floor 0 = ground, 1 = 2nd, 2 = 3rd)
# -------------------------------------------------
FIRE_ORIGINS = {
    "pantry":     {"label": "3rd floor - Pantry & Copy Room", "cell": (2, 14, 5)},
    "server":     {"label": "3rd floor - Server Room",        "cell": (2, 26, 20)},
    "workspace":  {"label": "2nd floor - Open Workspace",     "cell": (1, 12, 4)},
    "west_stair": {"label": "2nd floor - West stair landing", "cell": (1, 1, 16)},
    "lobby":      {"label": "Ground floor - Main Lobby",      "cell": (0, 12, 16)},
    "cafeteria":  {"label": "Ground floor - Cafeteria",       "cell": (0, 10, 2)},
    # A different place every run (chosen with the run's random seed among
    # furniture in the rooms of all three floors).
    "random":     {"label": "Random location (each run)",     "cell": None},
}

# -------------------------------------------------
# FIRE SEVERITY LEVELS (the three required experimental scenarios)
# -------------------------------------------------
SEVERITY_LEVELS = {
    "Low":      {"hazard_intensity": 0.6},
    "Moderate": {"hazard_intensity": 1.0},
    "Severe":   {"hazard_intensity": 2.0},
}

# -------------------------------------------------
# SCENARIO PRESETS (shown in the dashboard dropdown)
# -------------------------------------------------
PRESETS = {
    "Fire - Pantry (3rd floor)": {
        "description": "Baseline: fire in the top-floor pantry.",
        "settings": {"fire_origin": "pantry"},
    },
    "Fire - Server Room (3rd floor)": {
        "description": "Fire near the east stair core on the top floor.",
        "settings": {"fire_origin": "server"},
    },
    "Fire - Open Workspace (2nd floor)": {
        "description": "Fire in the busiest room of the middle floor.",
        "settings": {"fire_origin": "workspace"},
    },
    "Fire - West Stair (2nd floor)": {
        "description": "Fire in a stair core: one vertical route is lost.",
        "settings": {"fire_origin": "west_stair"},
    },
    "Fire - Lobby (Ground floor)": {
        "description": "Ground-floor fire close to both exits.",
        "settings": {"fire_origin": "lobby"},
    },
    "Fire - Cafeteria (Ground floor)": {
        "description": "Kitchen fire on the ground floor.",
        "settings": {"fire_origin": "cafeteria"},
    },
    "Fire + Blocked East Exit": {
        "description": "Pantry fire; the east exit is unavailable.",
        "settings": {"fire_origin": "pantry", "blocked": ["east_exit"]},
    },
    "Fire + Blocked West Stair": {
        "description": "Pantry fire; the west stair core is unavailable.",
        "settings": {"fire_origin": "pantry", "blocked": ["west_stair"]},
    },
    "Fire + Delayed Alarm (60 s)": {
        "description": "Pantry fire; the alarm sounds 60 s after ignition.",
        "settings": {"fire_origin": "pantry", "alarm_delay": 60.0},
    },
    "Delayed Alarm - Lifts Still Running": {
        "description": "Server-room fire far from the lifts; the alarm is 120 s late, so "
                       "the lifts keep working normally and early leavers ride them down "
                       "until the alarm or a lobby smoke detector triggers fire recall.",
        "settings": {"fire_origin": "server", "alarm_delay": 120.0, "elevator_users": 0.3},
    },
    "Firefighter Lift - West Stair Out of Use": {
        "description": "Server-room fire with the west stair out of use. The lifts are "
                       "recalled; firefighters entering on the west side may take the "
                       "firefighting lift with their key (Phase II) when it is quicker "
                       "than crossing to the east stair and the lift lobby is safe.",
        "settings": {"fire_origin": "server", "blocked": ["west_stair"], "ff_lift": 1},
    },
    "Night Power Failure": {
        "description": "Night-time fire in the open workspace. 30-90 s after it starts the "
                       "building power fails: emergency lighting only (slower walking, "
                       "more disorientation in smoke) and the lifts stop where they are.",
        "settings": {"fire_origin": "workspace", "power_failure": 1, "elevator_users": 0.2},
    },
    "Wheelchair Users - Evacuation Chairs": {
        "description": "More wheelchair users on the upper floors. They wait at the stair "
                       "landings; the fire wardens bring them down in evacuation chairs "
                       "after their sweep, and firefighters bring down anyone still waiting.",
        "settings": {"fire_origin": "server", "mobility_impaired": 0.15},
    },
    "Fire - Lobby, No Fire Brigade": {
        "description": "Lobby fire with no firefighter response (comparison).",
        "settings": {"fire_origin": "lobby", "firefighters": 0},
    },
    "Fire - Lobby, Slow Response (5 min)": {
        "description": "Lobby fire; brigade arrives after 300 s.",
        "settings": {"fire_origin": "lobby", "response_time": 300.0},
    },
    "Large Fire - Defensive Attack": {
        "description": "Brigade finds a large fire, nobody trapped: hoses from outside first.",
        "settings": {"fire_origin": "pantry", "hazard_intensity": 2.0, "fire_spread": 1.5,
                     "mobility_impaired": 0.0, "pre_movement_median": 10.0,
                     "response_time": 90.0, "response_variability": 0.0},
    },
    "Large Fire - People Trapped (Rescue)": {
        "description": "Large fire with people trapped: a rescue team runs in.",
        "settings": {"fire_origin": "server", "hazard_intensity": 2.0, "fire_spread": 1.5,
                     "mobility_impaired": 0.15, "response_time": 90.0,
                     "response_variability": 0.0},
    },
    "Severe Fire - Cafeteria (spreads upward)": {
        "description": "Severe ground-floor fire that climbs to the upper floors "
                       "before the brigade arrives.",
        "settings": {"fire_origin": "cafeteria", "hazard_intensity": 2.0,
                     "response_time": 120.0, "response_variability": 0.0},
    },
    "Sprinklers - Cafeteria Fire": {
        "description": "Same ground-floor fire as the Cafeteria preset, but the building "
                       "has automatic sprinklers.",
        "settings": {"fire_origin": "cafeteria", "sprinklers": 1},
    },
    "Sprinklers Overwhelmed - Severe Cafeteria Fire": {
        "description": "Same sprinklered cafeteria, but a severe, fast fire (high fuel load). "
                       "Heads open one by one as the ceiling jet heats their links, but the "
                       "fire grows faster than the water can control and can still flash over.",
        "settings": {"fire_origin": "cafeteria", "sprinklers": 1, "hazard_intensity": 2.0},
    },
    "Random Fire (anywhere)": {
        "description": "The fire starts in a different room every run, and a random number "
                       "of people may be cut off behind it.",
        "settings": {"fire_origin": "random", "trapped_max": 3},
    },
    "Ladder Rescue - Stairs Cut Off": {
        "description": "Fire in the west stair and the east stair closed: people upstairs "
                       "are cut off and the aerial ladder rescues them through windows.",
        "settings": {"fire_origin": "west_stair", "blocked": ["east_stair"],
                     "hazard_intensity": 1.6, "mobility_impaired": 0.1,
                     "response_time": 90.0, "response_variability": 0.0},
    },
    "Trapped Behind Fire - Shelter & Rescue": {
        "description": "Fire starts in the Boardroom doorway on the 3rd floor. 1-3 people "
                       "in the Archive behind it are cut off: they shelter in place, call "
                       "for help and wait for the firefighters to reach them.",
        "settings": {"fire_origin": [2, 8, 20], "trapped_room": ["Archive", 2, [1, 3]],
                     "hazard_intensity": 1.3, "mobility_impaired": 0.0},
    },
    "Trapped in Kitchenette - Shelter & Rescue": {
        "description": "Fire at the kitchenette door on the 2nd floor traps 1-4 people inside "
                       "the kitchenette; firefighters must knock the fire down to get them out.",
        "settings": {"fire_origin": [1, 8, 20], "trapped_room": ["Kitchenette", 1, [1, 4]],
                     "hazard_intensity": 1.3, "mobility_impaired": 0.0},
    },
    "No Wardens, Many Lift Users": {
        "description": "No trained fire wardens and 30 % of people head for the lifts first.",
        "settings": {"fire_wardens": 0, "elevator_users": 0.3},
    },
    "Earthquake - PEIS VII (Destructive)": {
        "description": "Destructive earthquake (PEIS VII, about 0.22 g at the ground, 0.5 g "
                       "on the top floor). Everyone drops, covers and holds for the 25 s of "
                       "shaking, then evacuates by the stairs. Ceiling tiles and fixtures fall, "
                       "shelves topple; aftershocks may follow.",
        "settings": {"hazard": "Earthquake", "eq_peis": 7},
    },
    "Earthquake - PEIS VIII (Very destructive)": {
        "description": "Very destructive earthquake (PEIS VIII, about 0.55 g at the ground). "
                       "Ceilings partly come down, doors jam, the power usually fails and the "
                       "lifts stop. Search & rescue teams force doors and free trapped people.",
        "settings": {"hazard": "Earthquake", "eq_peis": 8},
    },
    "Earthquake - PEIS IX (Devastating)": {
        "description": "Devastating shaking (PEIS IX). Heavy non-structural damage on every "
                       "floor, a stair flight may be destroyed. The model does not include "
                       "structural collapse of the building itself.",
        "settings": {"hazard": "Earthquake", "eq_peis": 9, "eq_duration": 35.0},
    },
    "Earthquake + Fire (gas leak)": {
        "description": "PEIS VIII earthquake; a gas leak or damaged wiring ignites a fire shortly "
                       "after the shaking stops (fire following earthquake). Debris and jammed "
                       "doors slow the escape while smoke spreads.",
        "settings": {"hazard": "Earthquake", "eq_peis": 8, "eq_fire": 2},
    },
    "Earthquake - Nobody Takes Cover": {
        "description": "Comparison case: the same PEIS VIII earthquake, but nobody drops, covers "
                       "and holds - half freeze on their feet, half try to run out while it "
                       "shakes. Shows what the drill procedure is worth.",
        "settings": {"hazard": "Earthquake", "eq_peis": 8, "eq_dch": 0.0},
    },
    "Earthquake - Lunchtime": {
        "description": "PEIS VIII earthquake at lunchtime: half the people are in the "
                       "ground-floor cafeteria.",
        "settings": {"hazard": "Earthquake", "eq_peis": 8, "time_of_day": 1},
    },
    "Evacuation Drill (no fire)": {
        "description": "Baseline drill with no hazard, for comparison.",
        "settings": {"hazard": "Drill"},
    },
}

DEFAULT_PRESET = "Fire - Pantry (3rd floor)"


def build_settings(preset=None, **overrides):
    """Return a complete settings dict: defaults <- preset <- overrides."""
    settings = dict(DEFAULT_SETTINGS)
    settings["blocked"] = list(DEFAULT_SETTINGS["blocked"])
    if preset is not None:
        if preset not in PRESETS:
            raise KeyError(f"Unknown preset: {preset}")
        settings.update(PRESETS[preset]["settings"])
    for key, value in overrides.items():
        if key not in DEFAULT_SETTINGS:
            raise KeyError(f"Unknown setting: {key}")
        settings[key] = value
    settings["blocked"] = list(settings["blocked"])
    return settings


def resolve_origin(origin, environment=None, rng=None):
    """Accept an origin key or a (floor, x, y) cell; return the cell.
    "random" picks a piece of furniture in a room (not a stair) with rng."""
    if isinstance(origin, str):
        if origin == "random":
            if environment is None or rng is None:
                raise ValueError("A random fire origin needs the building and the run's RNG")
            in_rooms = sorted(
                c for c in environment.furniture
                if environment.room_at(c) is not None
                and "stair" not in environment.room_at(c).lower())
            # Half the time: a doorway fire (e.g. a cart or bin in the
            # corridor just outside a room door), which can cut a room off.
            doorways = []
            for door in sorted(getattr(environment, "doors", ())):
                f, x, y = door
                for n in ((f, x, y - 1), (f, x, y + 1), (f, x - 1, y), (f, x + 1, y)):
                    if (environment.is_walkable(n) and environment.room_at(n) is None
                            and n not in environment.stair_flights
                            and n not in getattr(environment, "exits", ())):
                        doorways.append(n)
            if doorways and rng.random() < 0.5:
                return rng.choice(sorted(set(doorways)))
            return rng.choice(in_rooms)
        return FIRE_ORIGINS[origin]["cell"]
    return tuple(int(v) for v in origin)


def make_simulation(preset=None, seed=None, **overrides):
    """Convenience constructor used by the experiment and test scripts."""
    from simulation.engine import Simulation
    return Simulation(settings=build_settings(preset, **overrides), seed=seed)


# ---------------------------------------------------------------------
# SHORT DESCRIPTIONS shown in the dashboard (one line each). The longer
# text above is kept as "details" for documentation.
# ---------------------------------------------------------------------
SHORT_DESCRIPTIONS = {
    "Fire - Pantry (3rd floor)": "Baseline: fire in the top-floor pantry.",
    "Fire - Server Room (3rd floor)": "Fire near the east stair on the top floor.",
    "Fire - Open Workspace (2nd floor)": "Fire in the busiest room of the middle floor.",
    "Fire - West Stair (2nd floor)": "Fire inside the west stair: one way down is lost.",
    "Fire - Lobby (Ground floor)": "Ground-floor fire close to both exits.",
    "Fire - Cafeteria (Ground floor)": "Kitchen fire on the ground floor.",
    "Random Fire (anywhere)": "The fire starts in a different room every run.",
    "Fire + Blocked East Exit": "Pantry fire with the east exit unavailable.",
    "Fire + Blocked West Stair": "Pantry fire with the west stair unavailable.",
    "Fire + Delayed Alarm (60 s)": "Pantry fire; the alarm sounds 60 s late.",
    "Delayed Alarm - Lifts Still Running": "Server-room fire; the alarm is 120 s late, so the lifts keep running.",
    "Fire - Lobby, Slow Response (5 min)": "Lobby fire; the fire brigade arrives after 5 minutes.",
    "Fire - Lobby, No Fire Brigade": "Lobby fire with no fire brigade (comparison).",
    "Severe Fire - Cafeteria (spreads upward)": "Severe ground-floor fire that climbs to the upper floors.",
    "Large Fire - Defensive Attack": "Large fire, nobody trapped: firefighters attack from outside first.",
    "Large Fire - People Trapped (Rescue)": "Large fire with people trapped: a rescue team goes in.",
    "Sprinklers - Cafeteria Fire": "Cafeteria fire in a building with sprinklers.",
    "Sprinklers Overwhelmed - Severe Cafeteria Fire": "Severe cafeteria fire that can beat the sprinklers.",
    "Firefighter Lift - West Stair Out of Use": "Server-room fire with the west stair out of use; firefighters use the lift.",
    "Night Power Failure": "Night-time fire; the power fails and only emergency lights stay on.",
    "Wheelchair Users - Evacuation Chairs": "More wheelchair users on the upper floors.",
    "Trapped Behind Fire - Shelter & Rescue": "1-3 people cut off behind a 3rd-floor fire wait for rescue.",
    "Trapped in Kitchenette - Shelter & Rescue": "1-4 people trapped in the 2nd-floor kitchenette by a fire at its door.",
    "Ladder Rescue - Stairs Cut Off": "Both stairs cut off: the aerial ladder rescues people through windows.",
    "No Wardens, Many Lift Users": "No fire wardens, and 30 % of people head for the lifts.",
    "Earthquake - PEIS VII (Destructive)": "Destructive earthquake (PEIS VII, about 0.22 g at the ground).",
    "Earthquake - PEIS VIII (Very destructive)": "Very destructive earthquake (PEIS VIII, about 0.55 g at the ground).",
    "Earthquake - PEIS IX (Devastating)": "Devastating earthquake (PEIS IX).",
    "Earthquake + Fire (gas leak)": "PEIS VIII earthquake, then a gas leak starts a fire.",
    "Earthquake - Nobody Takes Cover": "PEIS VIII earthquake where nobody drops, covers and holds (comparison).",
    "Earthquake - Lunchtime": "PEIS VIII earthquake at lunchtime, with half the people in the cafeteria.",
    "Evacuation Drill (no fire)": "Drill with no hazard, for comparison.",
}
assert sorted(SHORT_DESCRIPTIONS) == sorted(PRESETS), "Every preset needs a short description"
for _name, _preset in PRESETS.items():
    _preset["details"] = _preset["description"]
    _preset["description"] = SHORT_DESCRIPTIONS[_name]


# ---------------------------------------------------------------------
# DASHBOARD MENU: disaster type -> groups -> presets
# (Only arranges the presets above; every preset appears exactly once.)
# ---------------------------------------------------------------------
DISASTER_MENU = [
    ("Fire", [
        ("Where the fire starts", [
            "Fire - Pantry (3rd floor)",
            "Fire - Server Room (3rd floor)",
            "Fire - Open Workspace (2nd floor)",
            "Fire - West Stair (2nd floor)",
            "Fire - Lobby (Ground floor)",
            "Fire - Cafeteria (Ground floor)",
            "Random Fire (anywhere)",
        ]),
        ("Blocked exits and delays", [
            "Fire + Blocked East Exit",
            "Fire + Blocked West Stair",
            "Fire + Delayed Alarm (60 s)",
            "Delayed Alarm - Lifts Still Running",
            "Fire - Lobby, Slow Response (5 min)",
            "Fire - Lobby, No Fire Brigade",
        ]),
        ("Bigger fires", [
            "Severe Fire - Cafeteria (spreads upward)",
            "Large Fire - Defensive Attack",
            "Large Fire - People Trapped (Rescue)",
        ]),
        ("Building safety systems", [
            "Sprinklers - Cafeteria Fire",
            "Sprinklers Overwhelmed - Severe Cafeteria Fire",
            "Firefighter Lift - West Stair Out of Use",
            "Night Power Failure",
        ]),
        ("People who need help", [
            "Wheelchair Users - Evacuation Chairs",
            "Trapped Behind Fire - Shelter & Rescue",
            "Trapped in Kitchenette - Shelter & Rescue",
            "Ladder Rescue - Stairs Cut Off",
            "No Wardens, Many Lift Users",
        ]),
    ]),
    ("Earthquake", [
        ("Earthquake strength", [
            "Earthquake - PEIS VII (Destructive)",
            "Earthquake - PEIS VIII (Very destructive)",
            "Earthquake - PEIS IX (Devastating)",
        ]),
        ("Variations", [
            "Earthquake + Fire (gas leak)",
            "Earthquake - Nobody Takes Cover",
            "Earthquake - Lunchtime",
        ]),
    ]),
    ("Drill", [
        ("No hazard", [
            "Evacuation Drill (no fire)",
        ]),
    ]),
]

DISASTER_LABELS = {"Fire": "Fire", "Earthquake": "Earthquake", "Drill": "Evacuation drill (no hazard)"}


def disaster_of(preset):
    """Disaster type a preset belongs to."""
    for disaster, groups in DISASTER_MENU:
        for _, names in groups:
            if preset in names:
                return disaster
    return PRESETS.get(preset, {}).get("settings", {}).get("hazard", "Fire")


_listed = [n for _, groups in DISASTER_MENU for _, names in groups for n in names]
assert sorted(_listed) == sorted(PRESETS), "Every preset must be in the menu exactly once"