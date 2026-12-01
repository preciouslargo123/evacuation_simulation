// Dashboard: talks to the Python simulation through its API and drives the 3D view.
import { SceneView } from './scene.js';
import { Sound } from './sound.js';

const $ = (id) => document.getElementById(id);
const api = {
  get: (path) => fetch(path, { cache: 'no-store' }).then(r => r.json()),
  post: (path, body = {}) => fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }).then(r => r.json()),
};

// Slider definitions: [key, label, format digits, scale, unit]
const SLIDERS = {
  scenarioSliders: [
    ['hazard_intensity', 'Fire strength', 1, 1, 'x'],
    ['fire_spread', 'Fire spread speed', 2, 1, 'x'],
    ['smoke_amount', 'Smoke amount', 2, 1, 'x'],
    ['alarm_delay', 'Alarm delay', 0, 1, ' s'],
  ],
  peopleSliders: [
    ['agent_count', 'Occupants', 0, 1, ''],
    ['walking_speed', 'Walking speed', 1, 1, 'x'],
    ['pre_movement_median', 'Reaction time (median)', 0, 1, ' s'],
    ['panic_sensitivity', 'Panic sensitivity', 2, 1, 'x'],
    ['mobility_impaired', 'Wheelchair users', 0, 100, ' %'],
    ['groups', 'In groups (families / colleagues)', 0, 100, ' %'],
    ['trapped_max', 'Late reactors who may get cut off (max per run)', 0, 1, ''],
    ['elevator_users', 'Head for the lifts first (work until fire recall)', 0, 100, ' %'],
    ['visitors', 'Visitors (know only the main entrance)', 0, 100, ' %'],
  ],
  brigadeSliders: [
    ['firefighters', 'Firefighters', 0, 1, ''],
    ['response_time', 'Response time (median)', 0, 1, ' s'],
    ['response_variability', 'Arrival-time variability', 0, 100, ' %'],
  ],
  buildingSliders: [
    ['fire_wardens', 'Fire wardens per floor', 0, 1, ''],
    ['warden_absence', 'Chance a warden is away', 0, 100, ' %'],
    ['doors_propped', 'Stair fire doors wedged open', 0, 100, ' %'],
  ],
  emsSliders: [
    ['ambulances', 'Ambulances', 0, 1, ''],
    ['ems_delay', 'Arrives after 1st fire truck', 0, 1, ' s'],
  ],
  quakeSliders: [
    ['eq_duration', 'Shaking duration', 0, 1, ' s'],
    ['eq_dch', 'People who drop, cover and hold', 0, 100, ' %'],
  ],
};
const PEIS = [[5, 'V'], [6, 'VI'], [7, 'VII'], [8, 'VIII'], [9, 'IX']];
const PEIS_TEXT = {
  5: 'V Strong: felt by most; hanging objects swing, a few things fall.',
  6: 'VI Very strong: many frightened; some lose balance; heavy furniture moves.',
  7: 'VII Destructive: hard to stand on upper floors; furniture topples; ceilings damaged.',
  8: 'VIII Very destructive: hard to stand even outside; ceilings come down, doors jam, power fails.',
  9: 'IX Devastating: people thrown to the ground; heavy damage everywhere (no structural collapse in this model).',
};
const EQ_FIRE = [[0, 'Never'], [1, 'HAZUS chance'], [2, 'Always']];
const FIRE_KEYS = new Set(['hazard_intensity', 'fire_spread', 'smoke_amount', 'alarm_delay']);
const TOGGLES = {
  quakeToggles: [['eq_aftershocks', 'Aftershocks'], ['eq_warning', 'Early warning']],
  safetyButtons: [['sprinklers', 'Sprinklers'], ['power_failure', 'Night power failure']],
  ladderButtons: [['ladder_truck', 'Aerial ladder truck'], ['ff_lift', 'Firefighter lift'],
    ['leave_bodies', 'Leave deceased in place']],
};
const sound = new Sound();
const BLOCKS = [['west_exit', 'West exit'], ['east_exit', 'East exit'],
                ['west_stair', 'West stair'], ['east_stair', 'East stair']];

let options = null;       // presets, ranges ...
let ctl = null;           // current preset / settings from the server
let view = null;
let state = null;
let layoutVersion = -1;
let history = [];
let speeds = [0.25, 0.5, 1, 2, 4, 8];
let lastMessage = '';
let toastTimer = null;
let replay = null;
let heatKind = '';        // heatmap shown over the floors ('' = none)        // replay: frame index being shown, or null = live

// ---------------------------------------------------------------------
function toast(text) {
  if (!text || text === lastMessage) return;
  lastMessage = text;
  const el = $('toast');
  el.textContent = text;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 4500);
}

function fmtTime(s) {
  s = Math.max(0, Math.floor(s));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function applyControl(data) {
  if (!data) return;
  ctl = data;
  if (data.message) toast(data.message);
  renderControls();
}

async function post(path, body) {
  const data = await api.post(path, body);
  applyControl(data);
  if (data.layout_version !== layoutVersion) await loadLayout();
  return data;
}

// ---------------------------------------------------------------------
// Panel construction
// ---------------------------------------------------------------------
// Which disaster a preset belongs to (from the server's menu).
function disasterOf(preset) {
  for (const d of options.disasters)
    for (const g of d.groups) if (g.presets.includes(preset)) return d.name;
  return null;
}

// Fill the scenario list with one disaster's presets, in labelled groups.
function fillPresets(disaster) {
  const d = options.disasters.find(x => x.name === disaster) || options.disasters[0];
  $('presetSelect').innerHTML = d.groups.map(g =>
    `<optgroup label="${g.label}">` +
    g.presets.map(n => `<option value="${n}">${n}</option>`).join('') + '</optgroup>').join('');
  $('presetSelect').dataset.disaster = d.name;
}

function buildPanel() {
  const ds = $('disasterSelect');
  ds.innerHTML = options.disasters.map(d => `<option value="${d.name}">${d.label}</option>`).join('');
  ds.onchange = () => {
    // Switching disaster loads that disaster's first scenario.
    const d = options.disasters.find(x => x.name === ds.value);
    fillPresets(ds.value);
    post('/api/preset', { name: d.groups[0].presets[0] });
  };
  fillPresets(options.disasters[0].name);
  // Analysis tab: fire and earthquake baselines, grouped the same way.
  $('anPreset').innerHTML = options.disasters.filter(d => d.name !== 'Drill').map(d =>
    d.groups.map(g => `<optgroup label="${d.name} - ${g.label}">` +
      g.presets.map(n => `<option value="${n}">${n}</option>`).join('') + '</optgroup>').join('')
  ).join('');
  $('anPreset').value = 'Fire - Cafeteria (Ground floor)';
  $('anStart').onclick = async () => {
    await api.post('/api/analysis/start', { preset: $('anPreset').value, runs: Number($('anRuns').value) });
    pollAnalysis();
  };
  $('anStop').onclick = () => api.post('/api/analysis/stop', {});
  $('anOutcome').onchange = () => renderAnalysis(lastAnalysis);
  $('presetSelect').onchange = () => post('/api/preset', { name: $('presetSelect').value });

  const sev = $('severityButtons');
  sev.innerHTML = '';
  for (const [name, value] of Object.entries(options.severity)) {
    const b = document.createElement('button');
    b.textContent = name;
    b.dataset.value = value;
    b.onclick = () => post('/api/setting', { key: 'hazard_intensity', value });
    sev.appendChild(b);
  }

  const pb = $('peisButtons');
  pb.innerHTML = '';
  for (const [v, name] of PEIS) {
    const b = document.createElement('button');
    b.textContent = name;
    b.dataset.value = v;
    b.onclick = () => post('/api/setting', { key: 'eq_peis', value: v });
    pb.appendChild(b);
  }
  const fb = $('eqFireButtons');
  fb.innerHTML = '';
  for (const [v, name] of EQ_FIRE) {
    const b = document.createElement('button');
    b.textContent = name;
    b.dataset.value = v;
    b.onclick = () => post('/api/setting', { key: 'eq_fire', value: v });
    fb.appendChild(b);
  }

  const os = $('originSelect');
  os.innerHTML = options.origins.map(o => `<option value="${o.key}">${o.label}</option>`).join('') +
    '<option value="custom" disabled>Custom (placed on the map)</option>';
  os.onchange = () => post('/api/setting', { key: 'fire_origin', value: os.value });

  $('btnPlaceFire').onclick = () => setPlacing(!view.placing);

  for (const [box, list] of Object.entries(SLIDERS)) {
    const el = $(box);
    el.innerHTML = '';
    for (const [key, label, digits, scale, unit] of list) {
      const [lo, hi, step] = options.ranges[key];
      const wrap = document.createElement('div');
      wrap.className = 'slider';
      wrap.dataset.key = key;
      wrap.innerHTML = `<div class="top"><span>${label}</span><b></b></div>
        <input type="range" min="${lo}" max="${hi}" step="${step}">`;
      const input = wrap.querySelector('input'), out = wrap.querySelector('b');
      const show = (v) => { out.textContent = (Number(v) * scale).toFixed(digits) + unit; };
      wrap._set = (v) => { input.value = v; show(v); };
      input.oninput = () => show(input.value);
      input.onchange = () => post('/api/setting', { key, value: Number(input.value) });
      el.appendChild(wrap);
    }
  }

  const bb = $('blockButtons');
  bb.innerHTML = '';
  for (const [key, label] of BLOCKS) {
    const b = document.createElement('button');
    b.textContent = label;
    b.dataset.key = key;
    b.onclick = () => {
      const blocked = new Set(ctl.settings.blocked);
      blocked.has(key) ? blocked.delete(key) : blocked.add(key);
      post('/api/setting', { key: 'blocked', value: [...blocked] });
    };
    bb.appendChild(b);
  }

  $('timeOfDay').onchange = () => post('/api/setting', { key: 'time_of_day', value: Number($('timeOfDay').value) });

  for (const [box, list] of Object.entries(TOGGLES)) {
    const el = $(box);
    el.innerHTML = '';
    for (const [key, label] of list) {
      const b = document.createElement('button');
      b.dataset.key = key;
      b.dataset.label = label;
      b.onclick = () => post('/api/setting', { key, value: ctl.settings[key] ? 0 : 1 });
      el.appendChild(b);
    }
  }

  $('btnSeed').onclick = () => post('/api/seed', { fixed: !ctl.fixed_seed, value: Number($('seedValue').value) });
  $('seedValue').onchange = () => post('/api/seed', { fixed: ctl.fixed_seed, value: Number($('seedValue').value) });

  // Tabs.
  document.querySelectorAll('.tabs button').forEach(b => {
    b.onclick = () => {
      document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
      document.querySelectorAll('.tab-body').forEach(x => x.classList.add('hidden'));
      $('tab-' + b.dataset.tab).classList.remove('hidden');
      if (b.dataset.tab === 'results') drawChart();
      if (b.dataset.tab === 'analysis') pollAnalysis();
    };
  });

  // Run controls.
  $('btnRun').onclick = () => {
    if (replay !== null) { setReplay(null); }        // back to the live run first
    post('/api/run', { running: !(state && state.running) });
  };
  $('btnStep').onclick = () => { setReplay(null); post('/api/step', { seconds: 1 }); };
  $('btnReport').onclick = () => window.open('/report', '_blank');
  $('timeline').oninput = () => {
    if (replay === null && state && state.running) post('/api/run', { running: false });
    setReplay(Number($('timeline').value));
  };
  $('btnLive').onclick = () => setReplay(null);
  $('btnReset').onclick = () => post('/api/reset');
  $('btnSlower').onclick = () => changeSpeed(-1);
  $('btnFaster').onclick = () => changeSpeed(1);
  $('btnExport').onclick = () => post('/api/export');

  // View controls.
  document.querySelectorAll('#floorButtons button').forEach(b => {
    b.onclick = () => setFloor(b.dataset.floor === 'all' ? null : Number(b.dataset.floor));
  });
  $('btnResetView').onclick = () => { setFollow(null); view.resetView(); };
  $('btnWalls').onclick = () => {
    view.setFullWalls(!view.fullWalls);
    $('btnWalls').textContent = view.fullWalls ? 'Walls: full' : 'Walls: low';
    $('btnWalls').classList.toggle('on', view.fullWalls);
  };
  $('btnRoof').onclick = () => { view.setRoof(!view.showRoof); $('btnRoof').classList.toggle('on', !!view.showRoof); };
  $('btnLabels').onclick = () => { view.showLabels = !view.showLabels; $('btnLabels').classList.toggle('on', view.showLabels); };
  $('btnCity').onclick = () => { view.setCity(!view.showCity); $('btnCity').classList.toggle('on', view.showCity); };
  $('heatSelect').onchange = () => {
    heatKind = $('heatSelect').value;
    $('heatLegend').hidden = !heatKind;
  };
  $('btnEffects').onclick = () => {
    const on = !$('btnEffects').classList.contains('on');
    view.setEffects(on); $('btnEffects').classList.toggle('on', on);
  };
  $('btnShadows').onclick = () => {
    const on = !$('btnShadows').classList.contains('on');
    view.setShadows(on); $('btnShadows').classList.toggle('on', on);
  };
  $('spacing').oninput = () => view.setSpacing(Number($('spacing').value));

  // Collapsible controls, hideable panel, full screen.
  $('btnTools').onclick = () => {
    const hide = !$('viewTools').classList.contains('collapsed');
    $('viewTools').classList.toggle('collapsed', hide);
    $('btnTools').classList.toggle('on', !hide);
    document.querySelector('.legend').classList.toggle('hidden', hide);
    $('camHint').classList.toggle('hidden', hide);
  };
  $('btnPanel').onclick = () => setPanel(document.body.classList.contains('panel-hidden'));
  $('btnFull').onclick = () => toggleFullscreen();
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement) setCinema(false);   // Esc pressed in the browser
  });
  // Playback bar on the 3D view: play / pause / resume, +1 s and speed.
  $('rbRun').onclick = () => $('btnRun').click();
  $('rbStep').onclick = () => $('btnStep').click();
  $('rbSlower').onclick = () => $('btnSlower').click();
  $('rbFaster').onclick = () => $('btnFaster').click();

  // Collapsible settings sections (open / closed is remembered).
  document.querySelectorAll('details.sect').forEach(d => {
    try {
      const v = localStorage.getItem('sect:' + d.dataset.key);
      if (v !== null) d.open = v === '1';
    } catch (e) { /* storage unavailable */ }
    d.addEventListener('toggle', () => {
      try { localStorage.setItem('sect:' + d.dataset.key, d.open ? '1' : '0'); } catch (e) { /* ignore */ }
    });
  });
  document.querySelectorAll('.sect-tools button').forEach(b => {
    b.onclick = () => b.closest('.tab-body').querySelectorAll('details.sect')
      .forEach(d => { d.open = b.dataset.all === 'open'; });
  });

  // Camera views, tour and graphics quality.
  $('viewSelect').onchange = () => {
    const v = $('viewSelect').value;
    if (v) { setFollow(null); setTour(false); view.viewPreset(v); }
    $('viewSelect').value = '';
  };
  $('btnTour').onclick = () => setTour(!view.tour);
  $('qualitySelect').onchange = () => view.setQuality($('qualitySelect').value);
  view.onQuality = (q, fps) => {
    $('qualitySelect').value = q;
    toast(`Graphics set to medium quality to keep the view smooth (${Math.round(fps)} frames/s).`);
  };
  $('btnNight').onclick = () => {
    const order = ['day', 'sunset', 'night'];
    setSky(order[(order.indexOf(view.skyMode || 'day') + 1) % order.length]);
  };
  $('btnSound').onclick = async () => {
    await sound.setEnabled(!sound.enabled);
    $('btnSound').classList.toggle('on', sound.enabled);
    $('btnSound').innerHTML = (sound.enabled ? '&#128266;' : '&#128263;') + ' Sound';
  };
  $('fcClose').onclick = () => setFollow(null);
}

function setFloor(f) {
  view.setFloor(f);
  document.querySelectorAll('#floorButtons button').forEach(b => {
    b.classList.toggle('on', (b.dataset.floor === 'all' && f === null) || Number(b.dataset.floor) === f && f !== null);
  });
}

function setFollow(key) {
  view.setFollow(key);
  $('followCard').classList.toggle('hidden', !key);
}

function setPlacing(on) {
  view.placing = on;
  $('btnPlaceFire').classList.toggle('on', on);
  $('btnPlaceFire').textContent = on ? 'Cancel' : 'Click to place';
  $('placeHint').classList.toggle('hidden', !on);
  $('scene').classList.toggle('placing', on);
}

function changeSpeed(dir) {
  const cur = state ? state.speed : 1;
  let i = speeds.findIndex(s => Math.abs(s - cur) < 1e-6);
  if (i < 0) i = 2;
  i = Math.max(0, Math.min(speeds.length - 1, i + dir));
  post('/api/speed', { speed: speeds[i] });
}

function renderControls() {
  if (!ctl || !options) return;
  const s = ctl.settings;
  const disaster = disasterOf(ctl.preset) || (s.hazard === 'Earthquake' ? 'Earthquake'
    : s.hazard === 'Drill' ? 'Drill' : 'Fire');
  if (document.activeElement !== $('disasterSelect')) $('disasterSelect').value = disaster;
  if ($('presetSelect').dataset.disaster !== disaster) fillPresets(disaster);
  if (document.activeElement !== $('presetSelect')) $('presetSelect').value = ctl.preset;
  const p = options.presets.find(x => x.name === ctl.preset);
  $('presetDesc').textContent = p ? p.description : '';
  const quake = s.hazard === 'Earthquake';
  const fire = s.hazard === 'Fire' || quake;      // fire settings matter if a fire follows the quake
  $('quakeBox').classList.toggle('hidden', !quake);
  $('fireBox').classList.toggle('hidden', quake);
  $('brigadeTitle').textContent = quake ? 'Search & rescue team (fire trucks)' : 'Fire brigade';
  for (const box of Object.keys(SLIDERS)) {
    for (const w of $(box).children) {
      w._set(s[w.dataset.key]);
      w.classList.toggle('disabled', FIRE_KEYS.has(w.dataset.key) && !fire ||
        (quake && w.dataset.key === 'alarm_delay'));
    }
  }
  if (document.activeElement !== $('originSelect'))
    $('originSelect').value = typeof s.fire_origin === 'string' ? s.fire_origin : 'custom';
  $('timeOfDay').value = String(s.time_of_day ?? 0);
  document.querySelectorAll('#blockButtons button').forEach(b => b.classList.toggle('on', s.blocked.includes(b.dataset.key)));
  for (const box of Object.keys(TOGGLES)) {
    for (const b of $(box).children) {
      const on = !!s[b.dataset.key];
      b.classList.toggle('toggle-on', on);
      b.textContent = `${b.dataset.label}: ${on ? 'ON' : 'OFF'}`;
      b.disabled = !fire;
    }
  }
  $('drillNote').classList.toggle('hidden', fire);
  $('btnSeed').classList.toggle('on', ctl.fixed_seed);
  $('btnSeed').textContent = ctl.fixed_seed ? 'Same seed every run' : 'New seed every run';
  $('seedValue').value = ctl.seed_value;
  $('seedValue').disabled = !ctl.fixed_seed;

  $('presetName').textContent = ctl.preset;
  let line = '';
  if (quake) {
    const roman = { 5: 'V', 6: 'VI', 7: 'VII', 8: 'VIII', 9: 'IX' }[s.eq_peis];
    const team = s.firefighters ? `rescue ${s.response_time.toFixed(0)} s` : 'no rescue team';
    line = `earthquake PEIS ${roman} · ${s.eq_duration.toFixed(0)} s shaking · ` +
      `${(s.eq_dch * 100).toFixed(0)}% take cover · aftershocks ${s.eq_aftershocks ? 'on' : 'off'} · ` +
      `fire: ${['never', 'HAZUS chance', 'always'][s.eq_fire]} · ` +
      `${s.eq_warning ? 'early warning · ' : ''}${team}`;
  } else if (fire) {
    const brigade = s.firefighters ? `brigade ${s.response_time.toFixed(0)} s (±${(s.response_variability * 100).toFixed(0)}%)` : 'no brigade';
    line = `strength ${s.hazard_intensity.toFixed(1)}x · spread ${s.fire_spread.toFixed(2)}x · smoke ${s.smoke_amount.toFixed(2)}x · alarm ${s.alarm_delay.toFixed(0)} s · ${brigade}`;
    if (s.blocked.length) line += ` · blocked: ${s.blocked.join(', ')}`;
  } else line = 'evacuation drill (no fire)';
  line += ` · seed ${ctl.seed_value}`;
  $('settingsLine').textContent = line;
}

// ---------------------------------------------------------------------
// State display
// ---------------------------------------------------------------------
// ---- sensitivity analysis -------------------------------------------------
let lastAnalysis = null;
let analysisTimer = null;
const fmtNum = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v)) ? '-' : v.toFixed(d);

async function pollAnalysis() {
  clearTimeout(analysisTimer);
  try {
    const a = await api.get('/api/analysis');
    renderAnalysis(a);
    if (a.status === 'running') analysisTimer = setTimeout(pollAnalysis, 1500);
  } catch (e) { analysisTimer = setTimeout(pollAnalysis, 3000); }
}

function renderAnalysis(a) {
  if (!a) return;
  lastAnalysis = a;
  const pct = a.total ? Math.round(100 * a.done / a.total) : 0;
  $('anBar').style.width = (a.status === 'done' ? 100 : pct) + '%';
  const eta = a.eta ? `, about ${Math.ceil(a.eta / 60)} min left` : '';
  $('anStatus').textContent = a.status === 'running' ? `Running ${a.done}/${a.total} (${a.message})${eta}`
    : a.status === 'done' ? `Done: ${a.total} runs, baseline "${a.baseline}", ${a.runs} runs per setting.`
    : a.status === 'idle' ? $('anStatus').textContent : a.message;
  $('anStart').disabled = a.status === 'running';
  const sel = $('anOutcome');
  if (!sel.options.length) sel.innerHTML = a.outcomes.map(o => `<option value="${o.key}">${o.label}</option>`).join('');
  if (!a.summary) { $('anResults').hidden = true; return; }
  $('anResults').hidden = false;
  const o = sel.value;
  const src = `/analysis/svg?o=${o}&t=${a.total}-${a.done}-${a.status}-${Date.now() >> 12}`;
  $('anChart').src = src;
  $('anSvg').href = src;
  const rows = a.summary.settings.map(e => {
    const v = e[o];
    return `<tr><td>${e.factor_label}</td><td>${e.level}</td><td>${fmtNum(v.mean)}</td>
      <td>${v.ci === null ? '-' : '&plusmn; ' + fmtNum(v.ci)}</td><td>${v.n}</td></tr>`;
  }).join('');
  $('anTable').innerHTML = `<tr><th>Factor</th><th>Setting</th><th>Mean</th><th>95% CI</th><th>n</th></tr>${rows}`;
}

function setReplay(i) {
  replay = i;
  $('btnLive').classList.toggle('on', i === null);
  $('replayBar').classList.toggle('replaying', i !== null);
}

function renderTimeline(st) {
  const n = st.replay ? st.frames : (st.frames || 0);
  const tl = $('timeline');
  tl.max = Math.max(0, n - 1);
  if (replay === null) tl.value = tl.max;
  $('replayTime').textContent = replay === null ? fmtTime(st.t) : `${fmtTime(st.t)} replay`;
}

const HEAT_UNITS = { crowd: ['', 's of people'], dose: ['', 'dose'], temp: ['20 °C', '°C'], deaths: ['', 'deaths'] };
function renderHeatLegend(st) {
  const h = st.heatmap;
  if (!heatKind || !h) return;
  const [low, unit] = HEAT_UNITS[h.kind];
  $('heatLow').textContent = low || '0';
  $('heatHigh').textContent = h.top ? `${h.kind === 'deaths' ? h.top.toFixed(0) : h.top.toFixed(h.kind === 'dose' ? 2 : 0)}+ ${unit}` : 'none yet';
}

function renderState(st) {
  renderTimeline(st);
  renderHeatLegend(st);
  if (!!st.power_out !== !!view.powerOut) {
    view.setPowerOut(!!st.power_out);
    // The night power-failure setting turns the scene to night; an
    // earthquake power cut in the daytime only puts the building lights out.
    if (st.power_out && !view.night && st.scenario !== 'Earthquake') {
      setSky('night');
    }
  }
  $('kTime').textContent = fmtTime(st.t);
  $('kInside').textContent = st.kpi.inside;
  $('kEvac').textContent = st.kpi.evacuated;
  $('kRescued').textContent = st.kpi.rescued;
  $('kInjured').textContent = st.kpi.injured;
  $('kCannot').textContent = st.kpi.cannot_move;
  $('kDead').textContent = st.kpi.dead;
  $('kEms').textContent = st.ems_text;
  const chip = $('runState');
  const mode = st.running ? 'running' : st.finished ? 'finished' : 'paused';
  chip.className = 'chip ' + mode;
  chip.textContent = `${st.running ? 'RUNNING' : st.finished ? 'FINISHED' : 'PAUSED'}  x${st.speed}`;
  $('speedLabel').textContent = 'x' + st.speed;
  const run = $('btnRun');
  run.innerHTML = st.running ? '&#10074;&#10074; Pause' : (st.t > 0 && !st.finished ? '&#9654; Resume' : '&#9654; Start');
  run.classList.toggle('pause', st.running);
  const rb = $('rbRun');
  rb.innerHTML = st.running ? '&#10074;&#10074;' : '&#9654;';
  rb.title = st.running ? 'Pause (Space)' : (st.t > 0 && !st.finished ? 'Resume (Space)' : 'Start (Space)');
  rb.classList.toggle('pause', st.running);
  $('rbSpeedLabel').textContent = 'x' + st.speed;
  $('hazardEvent').textContent = (st.event || '').toUpperCase();
  $('brigadeStatus').textContent = st.brigade_status;
  $('originText').textContent = st.origin_text || '';
  const lf = $('liftStatus');
  if (lf) {
    lf.textContent = st.lifts ? 'Lifts: ' + st.lifts.status : '';
    lf.className = 'ev-lift ' + (st.lifts ? st.lifts.mode.replace(' ', '-') : '');
  }
  toast(st.message);
  sound.update(st, view);
  renderDetail(st.detail);

  if (st.history_from === 0) history = [];
  history = history.slice(0, st.history_from).concat(st.history);

  if (!$('tab-results').classList.contains('hidden')) renderResults(st);
}

function renderDetail(detail) {
  const card = $('followCard');
  if (!view.follow) { card.classList.add('hidden'); return; }
  card.classList.remove('hidden');
  if (!detail) { $('fcTitle').textContent = 'Person no longer visible'; $('fcRows').innerHTML = ''; return; }
  $('fcTitle').textContent = detail.title;
  const html = detail.rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
  if ($('fcRows')._html !== html) { $('fcRows').innerHTML = html; $('fcRows')._html = html; }
}

function renderResults(st) {
  const m = st.metrics;
  const rows = [
    ['Evacuated on their own', m.evacuated - m.rescued, 'good'],
    ['Rescued by firefighters', m.rescued],
    ['Still inside (alive)', m.remaining],
    ['Waiting for rescue', m.awaiting_rescue],
    ['Trapped by fire', m.trapped],
    ['Injured (survived) / falls', `${m.injured} / ${m.falls}`],
    ['Cannot move (alive)', m.incapacitated],
    ['Casualties (deaths)', m.casualties, m.casualties ? 'bad' : ''],
    ['Bodies recovered', m.bodies_recovered],
    ['Areas searched', `${m.areas_searched} / ${m.areas_total}`],
    ['Patients treated (EMS)', `${m.patients_treated} / ${m.patients}`],
    ['Sent to hospital', m.sent_to_hospital],
    ['Evacuees checked by medics', m.evacuees_checked],
    ['Bystanders watching (peak)', `${m.bystanders} (${m.peak_bystanders})`],
    ['Average evacuation time', `${m.average_evacuation_time.toFixed(1)} s`],
    ['Last person out (own)', `${m.total_evacuation_time.toFixed(1)} s`],
    ['Mean hazard dose', m.mean_exposure.toFixed(3)],
    ['Peak crowd density', `${m.peak_density_per_m2.toFixed(2)} p/m²`],
    ['Mean panic (inside)', m.mean_panic.toFixed(2)],
    ['Burning / burnt (floors hit)', `${m.fire_cells} / ${m.burnt_cells} (${m.floors_on_fire})`],
    ['Extinguished by brigade', m.extinguished_cells],
    ['Brigade arrival', m.brigade_arrival_time ? `${m.brigade_arrival_time.toFixed(0)} s` : '-'],
    ['Ladder rescues', m.ladder_rescues],
    ['Sprinkler zones activated', `${m.sprinkler_activations} (${m.cells_put_out_by_sprinklers} cells out)`],
    ['People warned by wardens', m.people_warned_by_wardens],
    ['Went to the lifts (time lost)', `${m.lift_users} (${m.time_lost_at_lifts.toFixed(0)} s)`],
    ['Rode a lift down / stuck in a lift', `${m.rode_lift_down ?? 0} / ${m.stuck_in_lift ?? 0}`],
    ['Started behind the fire', m.started_behind_fire],
    ['Sheltered in place (called 911)', m.sheltered_in_place],
    ['Rooms that reached flashover', m.flashovers ?? 0],
    ['Hottest room (hot layer)', m.peak_room_temp ? `${m.peak_room_temp.toFixed(0)} °C` : '-'],
  ];
  const at = $('asetTable');
  if (at && m.aset_rset) {
    const f = (v) => v === null || v === undefined ? '-' : `${v.toFixed(0)} s`;
    at.innerHTML = '<tr><th>Floor</th><th>ASET</th><th>RSET</th><th>Margin</th><th>Left late</th></tr>' +
      m.aset_rset.map(r => `<tr class="${r.margin !== null && r.margin < 0 ? 'bad' : ''}"><td>${r.floor}</td>
        <td title="${r.reason || 'stayed tenable'}">${f(r.aset)}</td><td>${f(r.rset)}</td>
        <td>${r.margin === null ? '-' : (r.margin > 0 ? '+' : '') + r.margin.toFixed(0) + ' s'}</td>
        <td>${r.still_on_floor_at_aset}</td></tr>`).join('');
  }
  const grid = $('metricGrid');
  if (grid.children.length !== rows.length) {
    grid.innerHTML = rows.map(() => '<div class="metric"><span></span><b></b></div>').join('');
  }
  rows.forEach(([label, value, cls], i) => {
    const el = grid.children[i];
    el.className = 'metric ' + (cls || '');
    el.children[0].textContent = label;
    el.children[1].textContent = value;
  });
  const log = $('eventLog');
  const html = st.log.map(l => `<li>${l.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</li>`).join('');
  if (log._html !== html) { log.innerHTML = html; log._html = html; }
  drawChart(st.total);
}

function drawChart(total) {
  const c = $('chart');
  if (!c || c.offsetWidth === 0) return;
  const dpr = window.devicePixelRatio || 1;
  const w = c.offsetWidth, h = c.offsetHeight;
  if (c.width !== w * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const g = c.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  total = total || (state ? state.total : 1) || 1;
  const pad = 22;
  g.strokeStyle = '#2c3a4e'; g.lineWidth = 1;
  g.font = '10px Segoe UI, sans-serif'; g.fillStyle = '#93a1b5';
  for (let i = 0; i <= 4; i++) {
    const y = 6 + (h - pad - 6) * i / 4;
    g.beginPath(); g.moveTo(pad, y); g.lineTo(w - 4, y); g.stroke();
    g.fillText(String(Math.round(total * (1 - i / 4))), 2, y + 3);
  }
  if (history.length < 2) return;
  const tMax = Math.max(10, history[history.length - 1][0]);
  const X = (t) => pad + (w - pad - 6) * t / tMax;
  const Y = (v) => 6 + (h - pad - 6) * (1 - v / total);
  for (const [idx, colour] of [[1, '#3cc07a'], [2, '#4f9be8'], [3, '#e5483c']]) {
    g.strokeStyle = colour; g.lineWidth = 2; g.beginPath();
    history.forEach((r, i) => { const x = X(r[0]), y = Y(r[idx]); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  }
  g.fillText(fmtTime(tMax), w - 30, h - 6);
  g.fillText('0:00', pad, h - 6);
}

// ---------------------------------------------------------------------
// Loops
// ---------------------------------------------------------------------
async function loadLayout() {
  const layout = await api.get('/api/layout');
  layoutVersion = layout.layout_version;
  view.setLayout(layout);
  history = [];
}

async function poll() {
  try {
    const sel = view.follow ? `&sel=${view.follow}` : '';
    const heat = heatKind ? `&heat=${heatKind}` : '';
    const st = replay === null ? await api.get(`/api/state?since=${history.length}${sel}${heat}`)
      : await api.get(`/api/frame?i=${replay}`);
    if (st.layout_version !== layoutVersion) {
      setReplay(null);
      await loadLayout();
      const fresh = await api.get('/api/options');
      applyControl(fresh);
    }
    state = st;
    view.setState(st);
    renderState(st);
    $('loading').classList.add('hidden');
  } catch (e) {
    $('loading').classList.remove('hidden');
    $('loading').textContent = 'Lost connection to Python. Is web_app.py still running?';
  }
  setTimeout(poll, 50);
}

// Full screen: only the 3D simulation is shown (no bars, panel or buttons).
function setCinema(on) {
  document.body.classList.toggle('fullscreen', on);
  if (on) {
    const h = $('fsHint');
    h.classList.remove('fade');
    clearTimeout(setCinema.timer);
    setCinema.timer = setTimeout(() => h.classList.add('fade'), 2500);
  }
}

function setPanel(show) {
  document.body.classList.toggle('panel-hidden', !show);
  $('btnPanel').classList.toggle('on', show);
}

function toggleFullscreen() {
  if (document.body.classList.contains('fullscreen')) {
    setCinema(false);
    if (document.fullscreenElement) document.exitFullscreen();
    return;
  }
  setCinema(true);
  // Also make the browser window full screen (if the browser allows it).
  if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
}

// Landing page (editorial): the office alone at dusk in a dark street, a
// giant wordmark behind it, traffic and people moving. Hovering a scenario
// previews it (the pantry glows / the camera shakes); clicking runs it.
let landingStep = 0;          // 0 = closed, 1 = open

function showLanding(on) {
  const el = $('landing');
  if (on) {
    landingStep = 1;
    el.classList.remove('gone', 'leaving');
    requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add('ready')));
    document.body.classList.add('intro');
    view.setSky('sunset');
    view.setAttract(true);
  } else {
    landingStep = 0;
    el.classList.add('leaving');
    document.body.classList.remove('intro');
    view.setPreview(null);
    view.setAttract(false);
    setSky('day');
    view.viewPreset('overview');
    setTimeout(() => el.classList.add('gone'), 700);
  }
}

// Animated hand-over from the landing page to the simulation:
// 1) the landing page slides away, 2) a title card names the scenario while
// the scenario loads, 3) the city returns to daylight and the camera swoops
// in from high above while the simulation's panels slide into place.
let entering = false;
const SCENARIO_CARD = {
  fire: ['Building fire', 'Ignition in the 3rd-floor pantry', '#ff7a59'],
  quake: ['Earthquake', 'PEIS VIII ground shaking', '#f0b43c'],
  free: ['Free mode', 'All scenarios and parameters', '#5aa2f0'],
};

async function enterSimulation(btn) {
  if (entering) return;
  entering = true;
  const kind = btn.dataset.kind || 'free', [name, sub, colour] = SCENARIO_CARD[kind];
  btn.classList.add('picked');
  view.setPreview(null);
  const land = $('landing'), tr = $('lTrans');
  land.classList.add('l-exit');
  $('lTransName').textContent = name; $('lTransSub').textContent = sub;
  tr.style.setProperty('--trans-c', colour);
  tr.classList.remove('hidden');
  const load = btn.dataset.start ? post('/api/preset', { name: btn.dataset.start }) : Promise.resolve();
  await wait(420);
  tr.classList.add('show');                        // fade to the title card
  await Promise.all([load, wait(1350)]);
  // Behind the card: back to the normal city, camera high above it.
  landingStep = 0;
  land.classList.add('gone'); land.classList.remove('l-exit', 'leaving');
  btn.classList.remove('picked');
  view.setAttract(false);
  setSky('day');
  const L = view.layout;
  view.camera.position.set(L.width / 2 + 120, 150, L.height / 2 + 170);
  view.controls.target.set(L.width / 2, 0, L.height / 2);
  view.viewPreset('overview');
  if (view.flyTo) view.flyTo.speed = 1.5;          // a slow, smooth swoop
  document.body.classList.remove('intro');
  document.body.classList.add('app-enter');
  tr.classList.remove('show');                     // reveal: camera swoops in, panels slide in
  await wait(1400);
  tr.classList.add('hidden');
  document.body.classList.remove('app-enter');
  entering = false;
}

function wait(ms) { return new Promise(r => setTimeout(r, ms)); }

function landingFrame() { /* camera and wordmark are animated in the 3D view */ }

function initLanding() {
  let skip = false;
  try { skip = localStorage.getItem('intro:skip') === '1'; } catch (e) { /* storage unavailable */ }
  $('lSkip').checked = skip;
  $('lSkip').onchange = () => {
    try { localStorage.setItem('intro:skip', $('lSkip').checked ? '1' : '0'); } catch (e) { /* ignore */ }
  };
  const glow = () => {
    const L = view.layout, top = L.floors - 1;
    const r = (L.room_boxes || []).find(b => b[0] === top && /pantry/i.test(b[5])) || [top, 2, 2, 6, 6];
    return [(r[1] + r[3]) / 2, top * view.spacing + 2.2, (r[2] + r[4]) / 2];
  };
  document.querySelectorAll('.l-choice, .l-enter').forEach((b, i) => {
    const kind = b.dataset.kind;
    if (b.classList.contains('l-choice')) {
      b.onmouseenter = b.onfocus = () => {
        $('lIdx').textContent = `[0${[...b.parentNode.children].indexOf(b) + 1}]`;
        view.setPreview(kind === 'free' ? null : kind, glow());
      };
      b.onmouseleave = b.onblur = () => view.setPreview(null);
    }
    b.onclick = () => enterSimulation(b);
  });
  // Info sheets (About / Controls / Credits / Learn more).
  document.querySelectorAll('[data-sheet]').forEach(b => {
    b.onclick = () => {
      const sheet = $('lSheet');
      const same = !sheet.classList.contains('hidden') && sheet.dataset.open === b.dataset.sheet;
      sheet.classList.toggle('hidden', same);
      sheet.dataset.open = b.dataset.sheet;
      sheet.querySelectorAll('[data-sheet-body]').forEach(d => { d.hidden = d.dataset.sheetBody !== b.dataset.sheet; });
    };
  });
  $('lSheetX').onclick = () => $('lSheet').classList.add('hidden');
  $('btnWelcome').onclick = () => showLanding(true);
  if (skip) { $('landing').classList.add('gone'); landingStep = 0; document.body.classList.remove('intro'); }
  else showLanding(true);
}

function setSky(mode) {
  view.setSky(mode);
  const name = { day: 'Day', sunset: 'Sunset', night: 'Night' }[mode];
  $('btnNight').textContent = 'Sky: ' + name;
  $('btnNight').classList.toggle('on', mode !== 'day');
}

function setTour(on) {
  view.setTour(on);
  $('btnTour').classList.toggle('on', on);
}

let lastFrame = performance.now();
function frame() {
  const now = performance.now(), fdt = Math.min(0.1, (now - lastFrame) / 1000);
  lastFrame = now;
  view.render();
  if (landingStep) landingFrame(fdt);
  requestAnimationFrame(frame);
}

function keyboard(e) {
  if (landingStep) {                 // landing page: only Enter / Esc
    if (e.key === 'Enter' && e.target.tagName !== 'BUTTON') { e.preventDefault(); document.querySelector('.l-enter').click(); }
    else if (e.key === 'Escape') $('lSheet').classList.add('hidden');
    return;
  }
  if (e.key === '?' && e.target.tagName !== 'INPUT') { showLanding(true); return; }
  if (e.key === 'Escape' && document.body.classList.contains('fullscreen')) {
    setCinema(false);
    if (document.fullscreenElement) document.exitFullscreen();
    return;
  }
  if (e.key === 'Escape') {          // works even after using a slider or dropdown
    if (e.target.blur) e.target.blur();
    setPlacing(false);
    setFollow(null);
    return;
  }
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  const k = e.key.toLowerCase();
  if (k === ' ') { e.preventDefault(); $('btnRun').click(); }
  else if (k === 'r') $('btnReset').click();
  else if (k === '+' || k === '=') changeSpeed(1);
  else if (k === '-') changeSpeed(-1);
  else if (k === '0') setFloor(null);
  else if (['1', '2', '3'].includes(k)) setFloor(Number(k) - 1);
  else if (k === 'l') $('btnLabels').click();
  else if (k === 'g') $('btnCity').click();
  else if (k === 'w') $('btnWalls').click();
  else if (k === 'v') { setFollow(null); view.resetView(); }
  else if (k === 'f' && e.shiftKey) toggleFullscreen();
  else if (k === 'f') setPlacing(!view.placing);
  else if (k === 'p') $('btnPanel').click();
  else if (k === 'o') $('btnRoof').click();
  else if (k === 'h') $('btnTools').click();
  else if (k === 't') $('btnTour').click();
  else if (k === 'n') $('btnNight').click();
  else if (k === 'm') $('btnSound').click();
  else if (k === 's') $('btnStep').click();
}

async function main() {
  view = new SceneView($('scene'), $('labels'));
  if (window.innerHeight < 860) document.querySelector('.legend').open = false;
  options = await api.get('/api/options');
  speeds = options.speeds;
  buildPanel();
  applyControl(options);
  await loadLayout();
  window.addEventListener('keydown', keyboard);

  // Place the fire by clicking in the 3D view.
  let down = null;
  $('scene').addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  $('scene').addEventListener('pointerup', async (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || e.button !== 0) return;
    if (!view.placing) {
      const key = view.pickEntity(e.clientX, e.clientY);
      if (key) setFollow(key);
      else if (view.follow) setFollow(null);     // click on empty space: stop following
      return;
    }
    const cell = view.pickCell(e.clientX, e.clientY);
    if (!cell) { toast('Click inside the building outline.'); return; }
    const res = await post('/api/place_fire', cell);
    if (res.ok) setPlacing(false);
  });

  initLanding();
  poll();
  frame();
  window.__app = { view, get state() { return state; } };   // for testing
}

main();