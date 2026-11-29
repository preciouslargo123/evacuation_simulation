// Sound effects made with the Web Audio API (no audio files needed):
// fire alarm bell (temporal-3 pattern), sirens of emergency vehicles on the
// way, crackling fire, and water from hoses and sprinklers.
// Browsers only allow sound after a click, so it starts switched off.

export class Sound {
  constructor() {
    this.ctx = null;
    this.enabled = false;
    this.volume = 0.6;
  }

  _noise(seconds = 2) {
    const ctx = this.ctx;
    const buf = ctx.createBuffer(1, ctx.sampleRate * seconds, ctx.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    return src;
  }

  _build() {
    const ctx = this.ctx = new (window.AudioContext || window.webkitAudioContext)();
    this.master = ctx.createGain();
    this.master.gain.value = this.volume;
    this.master.connect(ctx.destination);
    const bus = () => { const g = ctx.createGain(); g.gain.value = 0; g.connect(this.master); return g; };

    // --- Alarm bell: a 950 Hz tone struck ~18 times a second, in the
    //     "temporal-3" pattern (3 x 0.5 s on / 0.5 s off, then 1.5 s off).
    this.alarmBus = bus();
    const bell = ctx.createOscillator(); bell.type = 'square'; bell.frequency.value = 950;
    const bellTone = ctx.createBiquadFilter(); bellTone.type = 'bandpass'; bellTone.frequency.value = 1900; bellTone.Q.value = 1.5;
    const strike = ctx.createGain(); strike.gain.value = 0.5;
    const lfo = ctx.createOscillator(); lfo.frequency.value = 18;
    const lfoAmt = ctx.createGain(); lfoAmt.gain.value = 0.5;
    lfo.connect(lfoAmt).connect(strike.gain);
    this.pattern = ctx.createGain(); this.pattern.gain.value = 0;
    bell.connect(bellTone).connect(strike).connect(this.pattern).connect(this.alarmBus);
    bell.start(); lfo.start();
    this._schedulePattern();
    this._patternTimer = setInterval(() => this._schedulePattern(), 4000);

    // --- Siren: a wailing tone sweeping up and down.
    this.sirenBus = bus();
    const siren = ctx.createOscillator(); siren.type = 'sawtooth'; siren.frequency.value = 950;
    const sweep = ctx.createOscillator(); sweep.frequency.value = 0.22;
    const sweepAmt = ctx.createGain(); sweepAmt.gain.value = 380;
    sweep.connect(sweepAmt).connect(siren.frequency);
    const sirenTone = ctx.createBiquadFilter(); sirenTone.type = 'lowpass'; sirenTone.frequency.value = 2200;
    siren.connect(sirenTone).connect(this.sirenBus);
    siren.start(); sweep.start();

    // --- Fire: low roar plus random crackles.
    this.fireBus = bus();
    const roar = this._noise();
    const roarTone = ctx.createBiquadFilter(); roarTone.type = 'lowpass'; roarTone.frequency.value = 260;
    roar.connect(roarTone).connect(this.fireBus);
    roar.start();
    const crackle = this._noise();
    const crackTone = ctx.createBiquadFilter(); crackTone.type = 'bandpass'; crackTone.frequency.value = 2400; crackTone.Q.value = 0.8;
    this.crackGain = ctx.createGain(); this.crackGain.gain.value = 0;
    crackle.connect(crackTone).connect(this.crackGain).connect(this.fireBus);
    crackle.start();
    this._crackTimer = setInterval(() => {
      const t = ctx.currentTime;
      if (Math.random() < 0.55) {
        const amp = 0.4 + Math.random() * 1.6;
        this.crackGain.gain.setValueAtTime(amp, t);
        this.crackGain.gain.exponentialRampToValueAtTime(0.001, t + 0.03 + Math.random() * 0.05);
      }
    }, 45);

    // --- Water: hiss of hoses and sprinklers.
    this.waterBus = bus();
    const water = this._noise();
    const waterTone = ctx.createBiquadFilter(); waterTone.type = 'highpass'; waterTone.frequency.value = 2500;
    water.connect(waterTone).connect(this.waterBus);
    water.start();
  }

  _schedulePattern() {
    if (!this.ctx) return;
    const g = this.pattern.gain, t0 = this.ctx.currentTime + 0.05;
    for (let k = 0; k < 3; k++) {
      g.setValueAtTime(1, t0 + k);
      g.setValueAtTime(0, t0 + k + 0.5);
    }
  }

  async setEnabled(on) {
    this.enabled = on;
    if (on && !this.ctx) this._build();
    if (!this.ctx) return;
    if (on) await this.ctx.resume();
    else await this.ctx.suspend();
  }

  _set(bus, value) {
    bus.gain.setTargetAtTime(Math.max(0, value), this.ctx.currentTime, 0.25);
  }

  // Called with every new state from Python and the 3D view (for distances).
  update(st, view) {
    if (!this.ctx || !this.enabled || !st) return;
    if (!st.running) {
      for (const b of [this.alarmBus, this.sirenBus, this.fireBus, this.waterBus]) this._set(b, 0);
      return;
    }
    const cam = view.camera.position;
    const L = view.layout;
    const near = (x, y, z, range) => {
      const d = Math.hypot(cam.x - x, cam.y - y, cam.z - z);
      return Math.max(0.08, Math.min(1, range / Math.max(1, d)));
    };
    const bx = L ? L.width / 2 : 15, bz = L ? L.height / 2 : 12;

    this._set(this.alarmBus, st.alarm ? 0.16 * near(bx, 6, bz, 50) : 0);

    let sirenNear = 0;
    for (const v of st.vehicles) if (v.on) sirenNear = Math.max(sirenNear, near(v.x, 2, v.y, 70));
    if (st.ladder && st.ladder.on) sirenNear = Math.max(sirenNear, near(st.ladder.x, 2, st.ladder.y, 70));
    this._set(this.sirenBus, 0.09 * sirenNear);

    const fireCells = st.fire.length / 3;
    const fireLevel = Math.min(1, Math.sqrt(fireCells) / 14);
    this._set(this.fireBus, fireCells ? 0.55 * fireLevel * near(bx, 4, bz, 45) : 0);

    const sprays = st.crews.filter(c => c.spray).length + (st.sprinklers ? st.sprinklers.length / 3 : 0) * 0.4;
    this._set(this.waterBus, Math.min(0.12, sprays * 0.035) * near(bx, 4, bz, 45));
  }
}