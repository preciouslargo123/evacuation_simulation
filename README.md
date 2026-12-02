# Simulating Occupant Behavior and Emergency Response in Building Fires and Earthquakes: An Agent-Based Approach

CS 3110 – Modeling and Simulation, SA3 project (Case 3 – Mobile Agent Simulation).

An agent-based simulation of the evacuation of a three-storey office building
during a **fire** or an **earthquake**. Each occupant is an autonomous agent
that notices the emergency, decides what to do, finds a route (A* search) and
moves through the building; fire wardens, firefighters / rescue teams and
paramedics are agents too. The results are shown in a 3D view in the web
browser.

---

## 1. Requirements

* Windows 10/11 (also works on macOS / Linux)
* Python 3.10 or newer (developed with Python 3.13)
* A modern web browser (Chrome, Edge or Firefox)
* One Python package: **numpy** (listed in `requirements.txt`)

No internet connection is needed to run it: the 3D library is included in
`web/vendor`.

## 2. Install (once)

Open PowerShell in the folder that contains the project.

```powershell
python -m venv .venv                 # create a virtual environment (optional)
.venv\Scripts\Activate.ps1           # activate it
cd evacuation_simulation
python -m pip install -r requirements.txt
```

If the virtual environment already exists (for example in the parent
`MODELING` folder), just activate it and skip the first line.

## 3. Run the simulation

```powershell
cd evacuation_simulation
python web_app.py
```

The browser opens **http://127.0.0.1:8765** (open it yourself if it does not).
Stop the program with **Ctrl+C** in PowerShell. After updating any file in
`web/`, press **Ctrl+F5** in the browser to load the new version.

How to use it:

1. Choose a **Disaster** (Fire, Earthquake or Evacuation drill) and a
   **scenario** from the drop-down lists.
2. Change the inputs on the **Scenario** and **People & Response** tabs
   (for example occupants, fire origin and spread, PEIS intensity, shaking
   duration, share who drop-cover-hold, wardens, sprinklers, brigade response
   time).
3. Press **Start**. Use the speed buttons, the floor buttons and the mouse
   (drag = rotate, right-drag = pan, wheel = zoom). Click a person for details.
4. The **CSV** button saves the run to the `results` folder (summary + timeline CSV).
5. The **Analysis** tab runs a sensitivity analysis (several runs per setting,
   mean and 95 % confidence interval).

View controls (on the 3D view):

| Control | Key | What it does |
|---|---|---|
| **Controls** | H | Show / hide the view toolbars and the legend |
| **Panel** | P | Show / hide the settings panel (small run controls appear on the view) |
| **Full screen** | Shift+F | Full-screen view (the panel is hidden; press again or Esc to leave) |
| **Camera view** | – | Fly to: overview, fire / damage area, assembly point, street level, top-down plan |
| **Tour** | T | Slow automatic orbit around the building |
| **Roof** | O | Show / hide the roof (when shown it hides the top floor) |
| **Sky** | N | Day, sunset or night |
| **Quality** | – | High = soft corner shadows + glow; Medium = glow only (chosen automatically on slow computers) |
| **Effects** | – | Turns all post-processing off (fastest) |

**Reproducibility:** switch the seed button to *Same seed every run*; the same
settings and seed then always give exactly the same run.

## 4. Verification

```powershell
python verify_model.py
```

Takes about 10 minutes and ends with `All verification checks passed.` It
checks the movement and safety rules in every scenario, the published
relations used by the model (e.g. FED dose, PEIS→PGA, HAZUS fragility), the
earthquake behavior (drop-cover-hold, seismic lift stop, damage growing with
intensity) and that a fixed seed reproduces a run exactly.

## 5. Experiments (several runs per scenario)

```powershell
python run_experiments.py --set severity --runs 10      # low / moderate / severe fire
python run_experiments.py --set response --runs 10      # fire brigade response time
python run_experiments.py --set safety --runs 10        # wardens and sprinklers
python run_experiments.py --set lifts --runs 10         # occupants using lifts
python run_experiments.py --set earthquake --runs 10    # PEIS VI, VII, VIII, IX
python run_experiments.py --set quake_cover --runs 10   # share who drop, cover and hold
python run_experiments.py --set sensitivity --runs 10   # one-at-a-time sensitivity (fire)
python run_experiments.py --set sensitivity --runs 10 --baseline "Earthquake - PEIS VIII (Very destructive)"
```

Every configuration uses the same seeds (1000, 1001, …: common random
numbers). Each set writes to `results/`:

* `experiment_<set>_runs.csv` – one row per run (all indicators)
* `experiment_<set>_summary.csv` – mean and standard deviation per configuration
* `experiment_<set>_table.md` – comparison table (mean ± SD) for the report

## 6. Project structure

```
evacuation_simulation/
├── web_app.py             web server + browser interface (start here)
├── verify_model.py        verification checks
├── run_experiments.py     experiments with several runs per scenario
├── config.py              shared constants (grid size, walking speed, ...)
├── requirements.txt
├── algorithms/
│   └── pathfinding.py     A* route search on the 3D grid
├── hazards/
│   ├── base.py            common hazard interface
│   ├── fire.py            fire spread, smoke and heat, sprinklers
│   ├── earthquake.py      shaking, damage, aftershocks, fire after the quake
│   └── drill.py           no hazard (baseline drill)
├── simulation/
│   ├── engine.py          the simulation loop, metrics
│   ├── environment.py     the building (3 floors, rooms, doors, stairs, exits)
│   ├── agents.py          occupants and fire wardens
│   ├── responders.py      firefighters / search-and-rescue team
│   ├── medical.py         ambulances, paramedics, triage
│   ├── elevators.py       lifts (fire recall, seismic stop)
│   ├── city.py            streets, traffic and people outside
│   ├── scenarios.py       settings and scenario presets
│   ├── analysis.py        sensitivity analysis
│   └── readable_export.py exported CSV reports
├── web/                   browser interface (HTML, CSS, JavaScript, 3D view)
│   └── vendor/            three.js (3D library)
└── results/               exported runs and experiment results
```

## 7. Model summary

* **Approach:** agent-based, discrete time step (0.05 s), 3D grid of
  0.5 m cells (3 floors × 30 × 24 cells).
* **Occupants:** pre-movement (reaction) time, route choice with A*, walking
  speed reduced by crowd density, smoke and injury, group behavior, panic,
  mobility-impaired people, fire wardens who sweep their floor.
* **Fire:** cellular spread, smoke layer and heat, Fractional Effective Dose
  (FED) for incapacitation and death, sprinklers, flashover, window flames.
* **Earthquake:** PHIVOLCS PEIS intensity converted to peak ground
  acceleration, floor amplification, HAZUS fragility for falling objects and
  fire ignition, drop-cover-hold, jammed doors, people pinned and freed by
  others, aftershocks (Båth's and Omori's laws), seismic lift stop.
* **Response:** fire brigade / search-and-rescue team, ambulances and
  paramedics with triage.

Values taken from published sources and values that are modeling
assumptions are marked in the comments at the top of each module
(`hazards/fire.py`, `hazards/earthquake.py`, `simulation/agents.py`, ...).
Time scales of fire growth and of the emergency response are compressed; the
results compare scenarios, they are not predictions for a real building.

## 8. Credits and third-party software

* **three.js r187** (with OrbitControls and the post-processing add-ons EffectComposer,
  RenderPass, GTAOPass, UnrealBloomPass, OutputPass and RoomEnvironment) – 3D rendering in the browser.
  MIT License, Copyright © 2010–2026 three.js authors, https://threejs.org.
  Included as `web/vendor/three.bundle.min.js`.
* **NumPy** – numerical arrays (BSD license), https://numpy.org.
* Python standard library (`http.server`, `json`, `random`, `statistics`, ...).

## 9. Use of AI-assisted tools

The authors used Claude (Anthropic), an AI assistant, during the development of this project. It was used to assist in writing and debugging parts of the program code, to design, and refine the 3D interface and landing page. All model rules, parameter values, experiment results, and text were reviewed, executed, and verified by the authors, who take full responsibility for the content of this work. The project uses the open-source libraries three.js (MIT License) and NumPy (BSD License).