"""Automated verification checks for the evacuation simulation.

Each check tests an implemented rule, not a desired outcome. Because the
model includes injuries and casualties, a run is NOT required to
evacuate everyone.

Run from the project folder:
    python verify_model.py
"""
import math

import numpy as np

from algorithms.pathfinding import astar
from simulation.environment import Building
from simulation.scenarios import PRESETS, build_settings, DEFAULT_PRESET
from simulation.engine import Simulation
from simulation.agents import CRAWL_SMOKE_LEVEL

DT = 0.05


def check_rules(sim, max_time):
    """Run a simulation and assert the movement, hazard and counting rules."""
    env = sim.environment
    hazard = sim.hazard

    assert all(env.is_walkable(a.cell) for a in sim.agents), "Invalid spawn cell"

    blocked_cores = [
        core for core in env.stair_cores
        if f"{core['name'].split()[0].lower()}_stair" in env.blocked
    ]
    blocked_cells = set()
    for core in blocked_cores:
        for f in range(env.floors):
            for x in range(core["west_x"], core["east_x"] + 1):
                for y in core["lane_a"] + core["lane_b"]:
                    blocked_cells.add((f, x, y))

    origin_floor = hazard.origin[0] if hasattr(hazard, "origin") else None

    lobby_cells = {tuple(c) for lift in getattr(env, "elevators", ()) for c in lift["lobby"]}

    sim.running = True
    previous = {a.id: a.cell for a in sim.agents}
    riding = set()
    for _ in range(int(max_time / DT)):
        sim.update(DT)

        # Conservation: every occupant is in exactly one outcome group.
        assert sim.evacuated + sim.casualties + sim.remaining == len(sim.agents)

        for a in sim.agents:
            if a.evacuated or a.recovered:
                continue
            old, new = previous[a.id], a.cell
            assert env.is_walkable(new) or new in hazard.fire, \
                f"Occupant {a.id} on invalid cell {new}"
            assert new not in blocked_cells, \
                f"Occupant {a.id} entered a blocked stair core at {new}"
            if a.in_lift is not None:
                riding.add(a.id)
                previous[a.id] = new
                continue
            if a.id in riding:
                riding.discard(a.id)
                assert new in lobby_cells or any(c in lobby_cells for c in env.neighbors(new)), \
                    f"Occupant {a.id} left a lift away from a lobby"
            elif new != old:
                assert new in env.neighbors(old) or old in env.neighbors(new), \
                    f"Occupant {a.id} jumped {old} -> {new}"
                if new[0] != old[0]:
                    assert new in env.stair_links.get(old, ()), \
                        f"Occupant {a.id} changed floor off the stairs {old} -> {new}"
            previous[a.id] = new

        # Crawling only happens in thick smoke.
        for a in sim.agents:
            if a.crawling and not a.evacuated:
                assert a.local_smoke >= CRAWL_SMOKE_LEVEL, f"Occupant {a.id} crawling without smoke"

        # Outside: paramedics and support crews never walk through the
        # building; bystanders never stand inside the safety cordon.
        W, H = env.width, env.height

        def in_footprint(pos):
            return 0.0 < pos[0] < W - 1.0 and 0.0 < pos[1] < H - 1.0
        if sim.ems is not None:
            for pm in sim.ems.paramedics:
                assert not in_footprint(pm.pos), f"Paramedic {pm.id} inside the building"
        if sim.brigade is not None:
            for ff in sim.brigade.firefighters:
                assert not (ff.support and ff.inside), "Commander/pump operator went inside"
        for p in sim.city.pedestrians:
            if p.state == "watching":
                assert not sim.city.inside_cordon(p.pos), "Bystander inside the cordon"

        # Firefighters follow the same movement rules inside the building.
        if sim.brigade is not None:
            for ff in sim.brigade.firefighters:
                if not ff.inside:
                    continue
                key = ("ff", ff.id)
                old = previous.get(key, ff.cell)
                new = ff.cell
                assert env.is_walkable(new) or new in hazard.fire or new in env.exits, \
                    f"Firefighter {ff.id} on invalid cell {new}"
                if new != old:
                    assert new in env.neighbors(old) or old in env.neighbors(new), \
                        f"Firefighter {ff.id} jumped {old} -> {new}"
                previous[key] = new
            assert sim.elapsed >= sim.brigade.arrival_time or not sim.brigade.firefighters, \
                "Firefighters deployed before the trucks arrived"

        # Hazard rules.
        for cell in hazard.fire:
            assert cell not in env.walls, f"Fire inside a wall at {cell}"
            # Fire may only reach another floor through the vertical-spread
            # rule (windows / floor openings), never by plain neighbour spread.
            if cell[0] != origin_floor:
                assert hazard.vertical_spread_time is not None and \
                    cell[0] in hazard.floors_reached, \
                    f"Fire reached floor {cell[0]} without vertical spread"
        for cell, value in hazard.smoke.items():
            assert cell not in env.walls, f"Smoke inside a wall at {cell}"
            assert 0.0 <= value <= 1.0 and math.isfinite(value)

        if sim.finished:
            break

    # Health states are consistent with the dose thresholds.
    for a in sim.agents:
        if a.casualty:
            assert a.incapacitated and a.injured
        if a.incapacitated and a.immobile_cause == "smoke":
            assert a.dose >= a.susceptibility
        if a.rescued:
            assert a.evacuated and sim.brigade is not None
        if a.evacuated:
            assert a.evacuation_time is not None

    # Furniture states are consistent with health.
    for cell, state in env.furniture_state.items():
        assert state in ("intact", "damaged", "burning", "destroyed", "toppled")
        if state == "destroyed":
            assert env.furniture_health[cell] == 0.0
            assert cell not in env._furniture_blocking

    return sim.metrics()


def check_building():
    report = Building().self_check()
    assert not report["unreachable_spawn_cells"]
    assert report["floors_reachable"] == [0, 1, 2]
    assert report["floor_changes_only_via_stair_flights"]
    assert not report["ordinary_cells_change_floor"]

    for blocked in (["east_exit"], ["west_exit"], ["west_stair"], ["east_stair"]):
        b = Building(blocked)
        assert not b.self_check()["unreachable_spawn_cells"], blocked

    for impossible in (["west_exit", "east_exit"], ["west_stair", "east_stair"]):
        try:
            Building(impossible)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Blocking {impossible} should be refused")

    start = (2, 3, 3)
    path = astar(start, Building().exits, Building(), lambda c: 0.0)
    assert path and path[-1][0] == 0, "No route from the top floor to an exit"


def check_reproducibility():
    settings = build_settings(DEFAULT_PRESET, agent_count=30)
    a = Simulation(settings=settings, seed=2026)
    b = Simulation(settings=settings, seed=2026)
    for sim in (a, b):
        sim.running = True
        for _ in range(int(150 / DT)):
            sim.update(DT)
            if sim.finished:
                break
    assert a.metrics() == b.metrics(), "Same seed gave different results"


def check_parameter_effects():
    """Parameters must change the model in the documented direction."""
    def burned(**overrides):
        sim = Simulation(settings=build_settings(DEFAULT_PRESET, agent_count=10,
                                                 **overrides), seed=7)
        for _ in range(int(90 / DT)):
            sim.hazard.update(DT)
        return len(sim.hazard.fire) + len(sim.hazard.burnt), \
            float(np.sum(sim.hazard.smoke_field))

    low_cells, low_smoke = burned(hazard_intensity=0.6)
    high_cells, high_smoke = burned(hazard_intensity=2.0)
    assert high_cells > low_cells, "Higher intensity should burn more cells"
    assert high_smoke > low_smoke, "Higher intensity should produce more smoke"

    _, normal_smoke = burned(smoke_amount=1.0)
    _, more_smoke = burned(smoke_amount=2.0)
    assert more_smoke > normal_smoke, "Smoke amount setting has no effect"

    drill = Simulation(settings=build_settings("Evacuation Drill (no fire)",
                                               agent_count=20), seed=3)
    m = check_rules(drill, 200)
    assert m["mean_exposure"] == 0.0 and m["casualties"] == 0, \
        "A drill must produce no exposure"

    # Firefighters must reduce the fire compared with no brigade.
    def lobby(**overrides):
        sim = Simulation(settings=build_settings("Fire - Lobby (Ground floor)",
                                                 agent_count=20, **overrides), seed=5)
        # Keep running after the evacuation phase so the brigade can work.
        sim.run_after_finish = True
        sim.running = True
        for _ in range(int(420 / DT)):
            sim.update(DT)
        return sim
    with_brigade = lobby(response_time=60.0)
    b = with_brigade.brigade
    assert len(b.searched) == len(b.search_points), "Building search did not finish"
    # EMS: every patient is triaged and treated, and only RED/YELLOW
    # patients are sent to hospital.
    patients = [a for a in with_brigade.agents if a.patient]
    assert all(a.treated_time is not None for a in patients), "Untreated patient left"
    assert all(a.triage in ("RED", "YELLOW") for a in patients if a.hospital), \
        "A GREEN patient was sent to hospital"
    assert all(a.recovered for a in with_brigade.agents if a.casualty), \
        "Not every casualty was recovered after the search"
    without = lobby(firefighters=0)
    assert with_brigade.brigade.extinguished > 0, "Firefighters extinguished nothing"
    assert len(with_brigade.hazard.burnt) + len(with_brigade.hazard.fire) <= \
        len(without.hazard.burnt) + len(without.hazard.fire), \
        "Firefighting should not increase the burned area"
    # Vertical spread depends on severity: with no brigade, a low-severity
    # ground-floor fire stays on its floor, a severe one climbs the building.
    def floors(intensity):
        sim = Simulation(settings=build_settings(
            "Fire - Cafeteria (Ground floor)", agent_count=10, firefighters=0,
            ambulances=0, hazard_intensity=intensity), seed=5)
        sim.running = True
        sim.run_after_finish = True
        for _ in range(int(300 / 0.1)):
            sim.update(0.1)
        return len(sim.hazard.floors_reached)
    low, severe = floors(0.6), floors(2.0)
    assert low == 1, f"Low-severity fire left its floor ({low} floors)"
    assert severe > low, "Severe fire should spread to more floors than a low one"

    # Crew roles: the work is divided. In a run with people inside, the
    # search crew does the rescues and the hose crew does most of the
    # firefighting; the city background never changes the results.
    sim = lobby(response_time=60.0)
    ffs = sim.brigade.firefighters
    roles = {ff.role for ff in ffs}
    assert {"attack", "search", "command", "pump"} <= roles, f"Missing roles: {roles}"
    hose = sum(ff.extinguished for ff in ffs if ff.role == "attack")
    searchers = sum(ff.extinguished for ff in ffs if ff.role == "search")
    assert hose > searchers, "Hose crew should do most of the firefighting"
    assert sum(ff.rescues for ff in ffs if ff.role == "attack") <= \
        sum(ff.rescues for ff in ffs if ff.role == "search"), \
        "Search crew should do the rescues"
    assert sim.ems.checked > 0, "Paramedics never checked any evacuee"
    quiet = Simulation(settings=build_settings("Fire - Lobby (Ground floor)",
                                               agent_count=20, response_time=60.0),
                       seed=7)
    quiet.city.update = lambda dt: None       # no traffic, no bystanders
    quiet.running = True
    quiet.run_after_finish = True
    busy = Simulation(settings=build_settings("Fire - Lobby (Ground floor)",
                                              agent_count=20, response_time=60.0),
                      seed=7)
    busy.running = True
    busy.run_after_finish = True
    for _ in range(int(200 / 0.1)):
        quiet.update(0.1)
        busy.update(0.1)
    skip = {"bystanders", "peak_bystanders"}
    mq = {k: v for k, v in quiet.metrics().items() if k not in skip}
    mb = {k: v for k, v in busy.metrics().items() if k not in skip}
    assert mq == mb, "City background changed the simulation results"
    assert busy.city.peak_bystanders > 0, "No bystanders gathered"

    # Fire wardens shorten the evacuation; people going to the (out of
    # service) lifts lengthen it; wardens cut the time lost at the lifts.
    def drill(**kw):
        avg, lost = [], []
        for seed in range(5):
            sim = Simulation(settings=build_settings("Evacuation Drill (no fire)", **kw), seed=seed)
            sim.running = True
            while sim.elapsed < 200 and not sim.finished:
                sim.update(0.1)
            m = sim.metrics()
            avg.append(m["average_evacuation_time"])
            lost.append(m["time_lost_at_lifts"])
        return sum(avg) / len(avg), sum(lost)
    no_w, _ = drill(fire_wardens=0, elevator_users=0.0)
    with_w, _ = drill(fire_wardens=1, elevator_users=0.0)
    lifts, lost_no_w = drill(fire_wardens=0, elevator_users=0.3)
    _, lost_w = drill(fire_wardens=1, elevator_users=0.3)
    assert with_w < no_w, "Fire wardens should shorten the average evacuation time"
    assert lifts > no_w, "Going to the lifts first should lengthen the evacuation"
    assert lost_w < lost_no_w, "Wardens should reduce the time lost waiting at the lifts"

    # Sprinklers limit the fire.
    def burnt(spr):
        sim = Simulation(settings=build_settings("Fire - Cafeteria (Ground floor)", agent_count=10,
                                                 firefighters=0, ambulances=0, sprinklers=spr), seed=3)
        sim.running = True
        sim.run_after_finish = True
        for _ in range(int(240 / 0.1)):
            sim.update(0.1)
        return len(sim.hazard.burnt) + len(sim.hazard.fire), sim.hazard.sprinkler_activations
    without, _ = burnt(0)
    with_spr, activations = burnt(1)
    assert activations >= 1 and with_spr < without, "Sprinklers should activate and limit the fire"

    # The aerial ladder rescues people cut off on the upper floors.
    sim = Simulation(settings=build_settings("Ladder Rescue - Stairs Cut Off"), seed=1000)
    sim.running = True
    sim.run_after_finish = True
    floors = []
    for _ in range(int(300 / 0.1)):
        before = {a.id: a.cell[0] for a in sim.agents if not a.evacuated}
        sim.update(0.1)
        for a in sim.agents:
            if a.id in before and a.evacuated and a.rescued and a.carried_by is None \
                    and sim.brigade.ladder.rescues and a.exit_used not in sim.environment.exits:
                floors.append(before[a.id])
    assert sim.brigade.ladder.rescues >= 1, "Ladder should rescue someone in the ladder preset"
    assert floors and min(floors) >= 1, "Ladder rescues must come from the upper floors"

    # Shelter in place: people cut off by fire shelter behind a closed door
    # (which the fire cannot pass while it holds), call for help, and are
    # rescued alive by the firefighters.
    saved = total = 0
    for seed in (1000, 1001, 1002):
        sim = Simulation(settings=build_settings("Trapped in Kitchenette - Shelter & Rescue"), seed=seed)
        sim.running = True
        sim.run_after_finish = True
        start = set(sim.trapped_start)
        trapped_ids = [a.id for a in sim.agents if a.cell in start]
        assert 1 <= len(trapped_ids) <= 4, "Kitchenette preset places 1-4 people"
        sheltered = set()
        for _ in range(int(400 / 0.1)):
            sim.update(0.1)
            hz = sim.hazard
            assert not (hz.closed_door & hz.burning).any(), "Fire burned through a closed door cell"
            sheltered |= {a.id for a in sim.agents if a.sheltering}
        trapped = [a for a in sim.agents if a.id in trapped_ids]
        assert sheltered >= set(trapped_ids), "Trapped occupants should shelter in place"
        assert sum("Emergency call" in line for line in sim.event_log) == len(trapped_ids), \
            "Each sheltering person calls for help"
        saved += sum(1 for a in trapped if a.rescued and not a.casualty)
        total += len(trapped)
    assert saved >= 0.75 * total, f"Most sheltering people should be rescued alive ({saved}/{total})"

    # Random fire location and people starting behind the fire: valid,
    # reproducible with the same seed, and different between seeds.
    from simulation.scenarios import resolve_origin
    origins, starts = set(), []
    for seed in range(12):
        a = Simulation(settings=build_settings("Random Fire (anywhere)"), seed=seed)
        b = Simulation(settings=build_settings("Random Fire (anywhere)"), seed=seed)
        assert a.hazard.origin == b.hazard.origin and a.trapped_start == b.trapped_start, \
            "Random fire / trapped placement must repeat with the same seed"
        env = a.environment
        o = a.hazard.origin
        assert o not in env.walls and o not in env.stair_flights and \
            (env.is_walkable(o) or o in env.furniture), "Random fire must start on a floor or furniture"
        behind = a._rooms_behind_fire()
        assert all(c in behind for c in a.trapped_start), "Cut-off people must start behind the fire"
        assert len(a.trapped_start) <= a.settings["trapped_max"]
        origins.add(a.hazard.origin)
        starts.append(len(a.trapped_start))
    assert len(origins) >= 6, "Random fire should start in different places"
    assert len(set(starts)) >= 2, "The number of people behind the fire should vary"

    # Response order: at a fire the first fire truck arrives before the
    # first ambulance (checked over many seeds and every preset).
    for name in PRESETS:
        if PRESETS[name]["settings"].get("hazard") == "Earthquake":
            continue        # earthquake: services come only when called (checked separately)
        for seed in range(20):
            sim = Simulation(settings=build_settings(name), seed=seed)
            if sim.brigade is not None and sim.ems is not None and \
                    sim.ems.ambulances and sim.brigade.trucks:
                assert sim.brigade.trucks[0].arrival_time < \
                    sim.ems.ambulances[0].vehicle.arrival_time, \
                    f"Ambulance arrived before the fire truck in {name}"


def check_lifts():
    """Lifts: normal service before any alarm, Phase I fire recall to the safe
    floor with doors open afterwards, and a power cut (shunt trip) when fire
    reaches the shaft."""
    from simulation.elevators import SMOKE_DETECTOR_LEVEL
    rode_total = 0
    for seed in (4, 7, 11):
        sim = Simulation(settings=build_settings("Delayed Alarm - Lifts Still Running"), seed=seed)
        lifts = sim.lifts
        sim.running = True
        seen_recall = False
        while sim.elapsed < 240 and not sim.finished:
            sim.update(DT)
            alarm = sim.elapsed >= sim.settings["alarm_delay"]
            smoky = any(lifts._lobby_smoke(f) >= SMOKE_DETECTOR_LEVEL for f in lifts.lifts)
            if lifts.mode == "normal":
                assert not alarm, "Lifts still in normal service after the alarm"
            else:
                seen_recall = True
            if not seen_recall:
                assert lifts.in_service, "Lifts out of service before any alarm or smoke"
            if lifts.mode == "recalled":
                for car in lifts.cars:
                    assert abs(car.pos - lifts.recall_floor) < 1e-6, "Recalled car not at the recall floor"
                    assert car.door > 0.99 or car.stuck, "Recalled car should park with its doors open"
                    assert not car.passengers, "Nobody should stay in a recalled car"
            if lifts.mode != "normal":
                for car in lifts.cars:
                    if lifts.mode == "firefighter" and car is lifts.ff_car:
                        continue          # firefighters drive this car with their key (Phase II)
                    if car.target is not None and not car.stuck:
                        assert car.target == lifts.recall_floor, "Recall must go non-stop to the recall floor"
        assert seen_recall, "Lifts never went into fire recall"
        rode_total += sum(1 for a in sim.agents if a.rode_lift)
    assert rode_total > 0, "Nobody rode a working lift before the recall"

    # Shunt trip: when fire reaches the shaft the cars stop where they are.
    sim = Simulation(settings=build_settings("Fire - Open Workspace (2nd floor)", elevator_users=0.3), seed=7)
    sim.running = True
    while sim.elapsed < 200 and sim.lifts.mode != "power cut":
        sim.update(DT)
    assert sim.lifts.mode == "power cut", "Fire at the shaft should cut the lift power"
    pos = [c.pos for c in sim.lifts.cars]
    for _ in range(100):
        sim.update(DT)
    assert pos == [c.pos for c in sim.lifts.cars], "Cars must not move after a power cut"


def check_new_behaviours():
    """Groups, counterflow, evacuation chairs, power failure, firefighter
    lift (Phase II) and leaving the deceased in place."""
    from simulation.agents import GROUP_MAX_WAIT, DARK_SPEED_FACTOR

    # ---- Groups --------------------------------------------------------
    sim = Simulation(settings=build_settings(DEFAULT_PRESET, groups=0.4), seed=5)
    assert sim.groups, "No groups formed"
    for g in sim.groups:
        assert 2 <= len(g) <= 4, "Group size outside 2-4"
        assert len({m.reaction_delay for m in g}) == 1, "A group must start together"
        assert len({m.cell[0] for m in g}) == 1, "A group starts on one floor"
    none = Simulation(settings=build_settings(DEFAULT_PRESET, groups=0.0), seed=5)
    assert not none.groups and not any(a.group for a in none.agents), "groups=0 must form none"
    sim.running = True
    for _ in range(int(240 / DT)):
        sim.update(DT)
    for a in sim.agents:
        assert a.group_wait <= GROUP_MAX_WAIT + 0.5, "Waited longer than the limit for the group"

    # ---- Counterflow and darkness: speed rules ---------------------------
    sim = Simulation(settings=build_settings(DEFAULT_PRESET), seed=2)
    env = sim.environment
    a = sim.agents[0]
    a.cell = next(iter(sorted(env.stair_flights)))
    a.status = "evacuating"
    base = a._effective_speed(env, 0)
    env.ff_on_stairs = [a.cell]
    slowed = a._effective_speed(env, 0)
    assert slowed < base and a.in_counterflow, "A climbing firefighter must slow people coming down"
    env.ff_on_stairs = []
    env.power_out = True
    assert abs(a._effective_speed(env, 0) - base * DARK_SPEED_FACTOR) < 1e-9, "Darkness factor not applied"
    env.power_out = False

    # ---- Evacuation chairs ---------------------------------------------------
    chairs = 0
    for seed in (1, 2, 3, 4):
        sim = Simulation(settings=build_settings("Wheelchair Users - Evacuation Chairs"), seed=seed)
        sim.run_after_finish = True
        sim.running = True
        for _ in range(int(420 / DT)):
            sim.update(DT)
            for p in sim.agents:
                if p.in_chair:
                    assert p.carried_by is not None, "In a chair without a helper"
        chairs += sum(1 for p in sim.agents if p.assisted_out)
        for p in sim.agents:
            if p.mobility_impaired and not p.casualty:
                assert p.evacuated, "A wheelchair user was left inside"
    assert chairs > 0, "Wardens never used an evacuation chair"

    # ---- Power failure -------------------------------------------------------
    sim = Simulation(settings=build_settings("Night Power Failure"), seed=3)
    sim.running = True
    t_fail = sim.power_fail_time
    assert 30.0 <= t_fail <= 90.0, "Power failure time outside 30-90 s"
    while sim.elapsed < t_fail + 1.0:
        sim.update(DT)
        assert sim.environment.power_out == (sim.elapsed >= t_fail), "Power went out at the wrong time"
    assert sim.lifts.mode == "power cut" and not sim.lifts.power, "Lifts must stop in a power failure"

    # ---- Firefighter lift (Phase II) ------------------------------------------
    trips = 0
    for seed in (5, 8):
        sim = Simulation(settings=build_settings("Firefighter Lift - West Stair Out of Use"), seed=seed)
        sim.run_after_finish = True
        sim.running = True
        for _ in range(int(300 / DT)):
            sim.update(DT)
            if sim.lifts.mode == "firefighter":
                assert sim.lifts.recall_floor == 0
        trips += sim.lifts.ff_trips
        assert not any(on_fire for _, on_fire in sim.lifts.ff_unloads), \
            "Firefighters got out of the lift on a floor on fire"
    assert trips > 0, "Firefighters never used the firefighting lift"
    off = Simulation(settings=build_settings("Firefighter Lift - West Stair Out of Use", ff_lift=0), seed=5)
    off.running = True
    for _ in range(int(300 / DT)):
        off.update(DT)
    assert off.lifts.ff_trips == 0, "Firefighter lift used although switched off"

    # ---- Leave the deceased in place -------------------------------------------
    for leave in (0, 1):
        sim = Simulation(settings=build_settings("Severe Fire - Cafeteria (spreads upward)",
                                                 hazard_intensity=2.5, smoke_amount=2.0,
                                                 leave_bodies=leave), seed=3)
        sim.run_after_finish = True
        sim.running = True
        for _ in range(int(520 / DT)):
            sim.update(DT)
        dead = [p for p in sim.agents if p.casualty]
        assert dead, "Test needs deaths"
        if leave:
            assert not any(p.recovered for p in dead), "Bodies moved although left in place"
            assert all(p.id in sim.brigade.found for p in dead), "Deceased not located"
        else:
            assert all(p.recovered for p in dead), "Bodies not recovered"
        assert sim.brigade.all_clear, "No all clear"


def check_fire_physics():
    """Room temperatures (MQH), flashover, heat dose (ISO 13571) and ASET/RSET."""
    import math as _m
    from hazards.fire import FLASHOVER_TEMP, AMBIENT_TEMP, WALL_HK, HRR_PER_CELL
    from simulation.agents import heat_fed_rate

    # Heat dose: about 4.3 min to incapacitation at 120 C, none below 40 C.
    assert abs(1.0 / (heat_fed_rate(120.0) * 60.0) - 5e7 * 120.0 ** -3.4) < 1e-9
    assert heat_fed_rate(30.0) == 0.0 and heat_fed_rate(300.0) > heat_fed_rate(150.0)

    sim = Simulation(settings=build_settings("Fire - Cafeteria (Ground floor)"), seed=3)
    h = sim.hazard
    k = next(i for i, z in enumerate(h.zones) if z["name"] == "Cafeteria")
    z = h.zones[k]
    # MQH formula as published, and agreement with Thomas's flashover estimate.
    q = 1000.0
    expected = 6.85 * (q * q / (z["vent"] * WALL_HK * z["surface"])) ** (1 / 3)
    assert abs(h.mqh_rise(k, q) - expected) < 1e-9
    q_fo = (((FLASHOVER_TEMP - AMBIENT_TEMP) / 6.85) ** 3 * z["vent"] * WALL_HK * z["surface"]) ** 0.5
    thomas = 7.8 * z["surface"] + 378.0 * z["vent"]
    assert thomas / 3 < q_fo < thomas * 3, f"Flashover HRR {q_fo:.0f} kW far from Thomas {thomas:.0f} kW"

    # Flashover: the whole room is involved soon after.
    sim.running = True
    t_fo = None
    while sim.elapsed < 200:
        sim.update(DT)
        if t_fo is None and h.flashed[k]:
            t_fo = sim.elapsed
        if t_fo is not None and sim.elapsed > t_fo + 30:
            break
    assert t_fo is not None, "Cafeteria fire never reached flashover"
    cells = (h.zone == k) & h.burnable
    involved = (h.burning | h.burnt_mask)[cells].mean()
    assert involved > 0.8, f"Only {involved:.0%} of the room involved 30 s after flashover"

    # Sprinklers keep the same fire below flashover (in most runs: 92 % reliable).
    kept = 0
    for seed in (1, 2, 3):
        sp = Simulation(settings=build_settings("Sprinklers - Cafeteria Fire"), seed=seed)
        sp.running = True
        for _ in range(int(150 / DT)):
            sp.update(DT)
        kept += not sp.hazard.flashed.any()
    assert kept >= 2, "Sprinklers should usually prevent flashover"

    # ASET / RSET bookkeeping.
    for row in sim.aset_rset():
        if row["aset"] is not None and row["rset"] is not None:
            assert abs(row["margin"] - (row["aset"] - row["rset"])) < 0.11
        if row["rset"] is not None:
            assert row["still_on_floor_at_aset"] == 0 or row["aset"] is not None


def check_fire_features_2():
    """Smoke layer, visibility, propped doors, windows, water supply,
    wardens per floor, visitors and time of day."""
    from simulation.agents import layer_interface, visibility_m, BELOW_LAYER_SHARE
    from simulation import responders as R

    # Smoke layer and visibility formulas.
    assert layer_interface(0.0) == 3.0 and layer_interface(0.6) == 0.0 and layer_interface(0.3) == 1.5
    assert abs(visibility_m(0.4) - 10.0) < 1e-9, "Jin: V = 8 / (2 x 0.4) = 10 m"
    sim = Simulation(settings=build_settings(DEFAULT_PRESET), seed=2)
    a = sim.agents[0]
    a.local_smoke, a.crawling = 0.2, False
    assert abs(a._breathing() - BELOW_LAYER_SHARE) < 1e-9, "Below the layer at c=0.2 standing"
    a.local_smoke = 0.4
    assert a._breathing() == 1.0, "Standing head in the layer at c=0.4"
    a.crawling = True
    assert abs(a._breathing() - BELOW_LAYER_SHARE) < 1e-9, "Crawling keeps the head below the layer"

    # Propped stair doors let more smoke into the stairs.
    stair = []
    for share in (0.0, 1.0):
        sim = Simulation(settings=build_settings("Fire - Pantry (3rd floor)", doors_propped=share), seed=3)
        assert len(sim.hazard.propped) == (0 if share == 0 else 12)
        sim.running = True
        for _ in range(int(60 / DT)):
            sim.update(DT)
        stair.append(float(sim.hazard.smoke_field[sim.hazard.stair_core].mean()))
    assert stair[1] > stair[0] * 1.5, f"Propped doors should fill the stairs with smoke {stair}"

    # Flashover breaks the windows; water only after the pump is running.
    sim = Simulation(settings=build_settings("Fire - Cafeteria (Ground floor)"), seed=3)
    sim.run_after_finish = True
    sim.running = True
    put_out_before_water = 0
    while sim.elapsed < 150:
        sim.update(DT)
        b = sim.brigade
        if not b.water_on:
            put_out_before_water = sum(f.extinguished for f in b.firefighters)
    assert sim.hazard.windows_broken.any() and sim.hazard.window_vent.any(), "Windows should break"
    assert put_out_before_water == 0, "No fire can be put out before there is water"
    assert sim.brigade.water_time is not None
    k = next(i for i, z in enumerate(sim.hazard.zones) if z["name"] == "Cafeteria")
    ff = sim.brigade.firefighters[0]
    ff._hoses = {}
    cell = tuple(int(v) for v in np.argwhere(sim.hazard.zone == k)[0])
    sim.hazard.zone_q[k] = 4 * R.HOSE_CAPACITY_KW
    assert abs(ff._capacity(sim.hazard, cell, R.HOSE_CAPACITY_KW) - 0.25) < 1e-9

    # Wardens per floor, sweeps shared out, absence.
    sim = Simulation(settings=build_settings(DEFAULT_PRESET, fire_wardens=2), seed=4)
    for f in range(sim.environment.floors):
        ws = [x for x in sim.agents if x.warden and x.cell[0] == f]
        assert 1 <= len(ws) <= 2
        rooms = set()
        for w in ws:
            assert not rooms & set(w.sweep), "Two wardens sweep the same room"
            rooms |= set(w.sweep)
        assert len(rooms) == len(sim._sweep_route(f, ws[0].cell)), "Some rooms not swept"
    away = Simulation(settings=build_settings(DEFAULT_PRESET, warden_absence=1.0), seed=4)
    assert not any(x.warden for x in away.agents) and len(away.absent_wardens) == 3

    # Visitors head for the main entrance they know.
    sim = Simulation(settings=build_settings("Fire - Pantry (3rd floor)", visitors=0.3, fire_wardens=0), seed=5)
    vis = [x for x in sim.agents if x.visitor]
    assert vis and not any(x.warden for x in vis)
    sim.running = True
    while sim.elapsed < 200 and not sim.finished:
        sim.update(DT)
    west = sum(1 for x in vis if x.evacuated and x.exit_choice == "West")
    assert west >= 0.7 * len(vis), f"Visitors should mostly use the entrance they know ({west}/{len(vis)})"

    # Time of day.
    lunch = Simulation(settings=build_settings(DEFAULT_PRESET, time_of_day=1), seed=6)
    x0, y0, x1, y1 = lunch.environment.rooms[(0, "Cafeteria")]
    in_cafe = sum(1 for x in lunch.agents if x.cell[0] == 0 and x0 <= x.cell[1] <= x1 and y0 <= x.cell[2] <= y1)
    assert in_cafe >= 0.45 * len(lunch.agents), "Lunchtime: about half the people in the cafeteria"
    evening = Simulation(settings=build_settings(DEFAULT_PRESET, time_of_day=2), seed=6)
    assert len(evening.agents) == round(lunch.settings["agent_count"] * 0.25)


def check_sprinklers():
    """Head-by-head activation (Alpert + RTI), and sprinklers that can be
    overwhelmed by a severe fire."""
    from hazards.fire import alpert_ceiling_jet, SPRINKLER_RTI, SPRINKLER_LINK_TEMP

    # Alpert as published (H = 3 m, Q = 1000 kW).
    dT, u = alpert_ceiling_jet(1000.0, 3.0, 0.3)
    assert abs(dT - 16.9 * 1000 ** (2 / 3) / 3 ** (5 / 3)) < 1e-9
    assert abs(u - 0.96 * (1000 / 3) ** (1 / 3)) < 1e-9
    dT, u = alpert_ceiling_jet(1000.0, 3.0, 2.0)
    assert abs(dT - 5.38 * (500) ** (2 / 3) / 3) < 1e-9
    assert abs(u - 0.195 * 1000 ** (1 / 3) * 3 ** 0.5 / 2 ** (5 / 6)) < 1e-9
    far, _ = alpert_ceiling_jet(1000.0, 3.0, 5.0)
    assert far < dT, "The ceiling jet cools with distance"

    # The heads nearest the fire open first.
    sim = Simulation(settings=build_settings("Sprinklers - Cafeteria Fire"), seed=2)
    h = sim.hazard
    origin = np.argwhere(h.burning)[0]
    sim.running = True
    while not h.head_open.any() and sim.elapsed < 120:
        sim.update(DT)
    assert h.head_open.any(), "No head opened"
    d = np.hypot(h.head_xyz[:, 1] - origin[1], h.head_xyz[:, 2] - origin[2])
    same_floor = h.head_xyz[:, 0] == origin[0]
    first = np.nonzero(h.head_open)[0]
    assert d[first].min() <= np.sort(d[same_floor])[2], "A far head opened before the near ones"
    assert h.head_link[first].min() >= SPRINKLER_LINK_TEMP

    # A normal fire is controlled; a severe one burns far more and is
    # sometimes overwhelmed (spreads past the sprinklers / flashes over).
    def run(strength, seed):
        sp = Simulation(settings=build_settings("Sprinklers - Cafeteria Fire", hazard_intensity=strength),
                        seed=seed)
        sp.running = True
        sp.run_after_finish = True
        for _ in range(int(180 / DT)):
            sp.update(DT)
        hz = sp.hazard
        return len(hz.burnt) + len(hz.fire), bool(hz.flashed.any()), len(hz.overwhelm_logged) > 0
    seeds = (1, 2, 3, 4)
    normal = [run(1.0, s) for s in seeds]
    severe = [run(2.0, s) for s in seeds]
    avg = lambda rows: sum(r[0] for r in rows) / len(rows)
    assert sum(not r[1] for r in normal) >= 3, f"Normal fires should usually be controlled {normal}"
    assert avg(severe) > 3 * avg(normal), f"Severe fires should burn far more {severe} vs {normal}"
    assert any(r[1] or r[2] for r in severe), "A severe fire should sometimes beat the sprinklers"
    return normal, severe


def check_earthquake():
    """Earthquake: published relations, drop-cover-hold, lifts, damage
    increasing with intensity, protection by taking cover, rescue, fire
    following the earthquake."""
    import math as _m
    from hazards.earthquake import (pga_from_mmi, pga_from_peis, floor_amplification,
                                    damage_probabilities, hazus_ignition_rate, NS_MEDIANS,
                                    QUAKE_START)

    # Worden et al. (2012) inverse, ASCE 7 amplification, HAZUS curves.
    assert abs(pga_from_mmi(7.0) - 10 ** ((7.0 + 1.60) / 3.70) / 981.0) < 1e-12
    assert abs(pga_from_mmi(4.0) - 10 ** ((4.0 - 1.78) / 1.55) / 981.0) < 1e-12
    assert 0.18 < pga_from_peis(7) < 0.26, "PEIS VII should be about 0.2 g"
    assert [floor_amplification(f, 3) for f in range(3)] == [1.0, 1 + 2 / 3, 1 + 4 / 3]
    for k, med in enumerate(NS_MEDIANS):
        assert abs(damage_probabilities(med)[k] - 0.5) < 1e-9, "Median = 50 % on the fragility curve"
    assert abs(hazus_ignition_rate(0.4) - (-0.025 + 0.59 * 0.4 - 0.29 * 0.16)) < 1e-12

    def run(name, seed, until=600.0, **over):
        sim = Simulation(settings=build_settings(name, **over), seed=seed)
        sim.running = True
        sim.run_after_finish = True
        h = sim.hazard
        end = h.shake_end
        moved_while_covering = False
        left_early = False
        last = {}
        while sim.elapsed < until:
            sim.update(DT)
            t = sim.elapsed
            for a in sim.agents:
                if a.covering and a.id in last and a.cell != last[a.id] and a.carried_by is None:
                    moved_while_covering = True
                last[a.id] = a.cell
                if a.evacuated and a.evacuation_time is not None and t < end and a.dch:
                    left_early = True
            if QUAKE_START + 7 < t < end - 8 and float(sim.settings["eq_dch"]) >= 1.0:
                standing = [a for a in sim.agents if not a.evacuated and not a.covering
                            and not a.incapacitated and not a.casualty and a.in_lift is None]
                assert not standing, f"{len(standing)} people not under cover at {t:.0f} s"
            if sim.finished and sim.brigade and sim.brigade.all_clear and \
                    all(ff.done for ff in sim.brigade.firefighters):
                break
        return sim, moved_while_covering, left_early

    # Drop, cover, hold: everyone takes cover, nobody moves or leaves while it shakes.
    sim, moved, early = run("Earthquake - PEIS VIII (Very destructive)", 2)
    assert not moved, "Someone walked while taking cover"
    assert not early, "Someone left before the shaking stopped"
    assert sim.lifts.seismic, "Seismic switch did not trip"
    assert all(c.floor is not None or c.stuck for c in sim.lifts.cars), "Lift left between floors"
    assert not any(a.rode_lift for a in sim.agents), "Someone rode a lift after the earthquake"

    # Damage grows with intensity (same seeds).
    fallen = {}
    for peis in (6, 7, 8):
        fallen[peis] = sum(len(run("Earthquake - PEIS VII (Destructive)", s, until=60,
                                   eq_peis=peis)[0].hazard.landed) for s in (1, 2, 3))
    assert fallen[6] < fallen[7] < fallen[8], f"Damage should grow with intensity {fallen}"

    # Taking cover protects; not taking cover gets people out sooner but hurts more.
    covered = [run("Earthquake - PEIS VIII (Very destructive)", s)[0] for s in (1, 2, 3, 4)]
    nocover = [run("Earthquake - Nobody Takes Cover", s)[0] for s in (1, 2, 3, 4)]
    inj_c = sum(m.metrics()["injured"] + m.metrics()["casualties"] for m in covered)
    inj_n = sum(m.metrics()["injured"] + m.metrics()["casualties"] for m in nocover)
    assert inj_n > 2 * inj_c, f"Not taking cover should injure far more ({inj_n} vs {inj_c})"
    avg_c = sum(m.metrics()["average_evacuation_time"] for m in covered)
    avg_n = sum(m.metrics()["average_evacuation_time"] for m in nocover)
    assert avg_n < avg_c, "People who do not take cover set off earlier"

    # Dispatch only on a report, never before the shaking stops; without a
    # fire it is a search & rescue team.
    for sim in covered:
        b = sim.brigade
        assert b.dispatched and b.dispatch_reason, "Nobody called for help"
        assert b.alarm_time >= sim.hazard.shake_end, "Dispatched before the shaking stopped"
        assert b.rescue_only == (not sim.hazard.ignited), "Wrong kind of response"
    # Trapped under debris: someone is trapped in strong shaking, and gets freed.
    trapped = sum(m.metrics()["pinned_under_debris"] for m in covered)
    assert trapped > 0, "Nobody was ever trapped under debris at PEIS VIII"
    # Self-help: occupants free colleagues and force doors / clear debris
    # themselves before (or without) the rescue team.
    self_help = sum(m.metrics()["freed_by_occupants"] + m.metrics()["obstructions_cleared_by_occupants"]
                    for m in covered)
    assert self_help > 0, "Occupants never helped themselves or each other"

    # Rescue: nobody alive is left inside; jammed doors get forced.
    forced = 0
    for sim in covered:
        left = [a.id for a in sim.agents if not a.evacuated and not a.casualty]
        assert not left, f"People left inside after the rescue: {left}"
        forced += sim.metrics()["obstructions_cleared"]
    assert forced > 0, "Rescuers never forced a door or cleared debris"

    # Fire following the earthquake.
    sim = run("Earthquake + Fire (gas leak)", 3, until=200)[0]
    assert sim.hazard.ignited and sim.hazard.ignition_time > sim.hazard.shake_end
    assert not sim.brigade.rescue_only, "A fire must bring fire engines"
    sim = run("Earthquake - PEIS VIII (Very destructive)", 3, until=200, eq_fire=0)[0]
    assert not sim.hazard.ignited and not sim.hazard.fire

    # Reproducible.
    a = run("Earthquake - PEIS VIII (Very destructive)", 5, until=150)[0].metrics()
    b = run("Earthquake - PEIS VIII (Very destructive)", 5, until=150)[0].metrics()
    assert a == b, "Same seed must give the same earthquake run"
    return fallen, inj_c, inj_n


if __name__ == "__main__":
    check_building()
    print("PASS: building connectivity, stair rules and blockages")

    check_reproducibility()
    print("PASS: reproducibility (same seed -> same results)")

    check_parameter_effects()
    print("PASS: parameter effects (intensity, smoke amount, drill, firefighting, EMS, truck-before-ambulance, vertical spread, crew roles, city, wardens, lifts, sprinklers, ladder, shelter in place, random fire)")

    check_lifts()
    print("PASS: lifts (normal service, fire recall, doors open at the recall floor, shunt-trip power cut)")
    check_new_behaviours()
    print("PASS: groups, counterflow, evacuation chairs, power failure, firefighter lift, deceased left in place")
    check_fire_physics()
    print("PASS: fire physics (MQH room temperature, flashover, sprinklers vs flashover, ISO 13571 heat dose, ASET/RSET)")
    check_fire_features_2()
    print("PASS: smoke layer, visibility, propped doors, windows, water supply, wardens per floor, visitors, time of day")
    check_sprinklers()
    print("PASS: sprinklers (Alpert ceiling jet, nearest heads open first, normal fire controlled, severe fire can overwhelm them)")
    check_earthquake()
    print("PASS: earthquake (PEIS->PGA, floor amplification, HAZUS damage, drop-cover-hold, seismic lift stop, damage grows with intensity, cover protects, rescue, fire after the quake)")

    for name in PRESETS:
        sim = Simulation(settings=build_settings(name, agent_count=20), seed=11)
        m = check_rules(sim, 240)
        print(f"PASS: {name:42s} | {m['evacuated']:2d}/{m['total']} out "
              f"({m['rescued']} rescued), {m['casualties']} casualties at {m['time']:.0f}s")

    print("All verification checks passed.")