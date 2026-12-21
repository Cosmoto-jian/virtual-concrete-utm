/* virtual UTM standalone demo — Guo-like law + series spring Km */
(() => {
  'use strict';

  const EMBEDDED_RIDGE = {
    version: 1,
    dataset: 'UCI Concrete Compressive Strength (Yeh 1998)',
    feature_names: ['cement', 'slag', 'fly_ash', 'water', 'superplasticizer', 'coarse_agg', 'fine_agg', 'age_days'],
    ridge: {
      alpha: 1.0,
      mean: [280.47254901960775, 76.31050245098042, 52.96419117647056, 181.98310049019585, 6.087726715686274, 974.6494852941177, 770.5542279411757, 46.631127450980394],
      scale: [104.20463252809934, 88.45450410902787, 63.13068169408251, 21.551651415722258, 5.955445978185856, 77.5606377593496, 80.17367315581893, 64.60509724398963],
      coef: [12.986620832483107, 9.291225874320062, 5.828509344944719, -3.1975091967850116, 1.9793988093643948, 1.5477086612107167, 2.0175093176973897, 7.196324281274753],
      intercept: 35.96584272154581,
      held_out: { RMSE: 11.069495901528088, MAE: 8.713100647064529, R2: 0.5299971431023903, MAPE_pct: 29.980782429361696 },
    },
    scope:
      'Maps mix proportions + age → scalar compressive strength f_c (MPa). Does not generate stress–strain curves or claim virtual-UTM Sim-to-Real fidelity.',
  };

  const GRADES = {
    C20: { fcu: 26.5, fc: 20.5, Ec: 25500, epsC0: 0.00172, alphaA: 2.15, alphaD: 0.74 },
    C30: { fcu: 37.2, fc: 28.5, Ec: 30000, epsC0: 0.00188, alphaA: 2.03, alphaD: 1.36 },
    C40: { fcu: 47.6, fc: 36.5, Ec: 32500, epsC0: 0.00198, alphaA: 1.9, alphaD: 1.94 },
    C50: { fcu: 57.4, fc: 43.5, Ec: 34500, epsC0: 0.00206, alphaA: 1.78, alphaD: 2.48 },
    C60: { fcu: 67.8, fc: 50.5, Ec: 36000, epsC0: 0.00214, alphaA: 1.65, alphaD: 3.0 },
    C80: { fcu: 88.5, fc: 62.0, Ec: 38000, epsC0: 0.0022, alphaA: 1.5, alphaD: 3.8 },
  };

  const CONTACT_GAP_MM = 0.15;

  function clamp(x, lo, hi) {
    return Math.min(hi, Math.max(lo, x));
  }

  function guoNormalized(x, alphaA, alphaD) {
    if (x <= 0) return 0;
    if (x <= 1) {
      return alphaA * x + (3 - 2 * alphaA) * x * x + (alphaA - 2) * x * x * x;
    }
    const dx = x - 1;
    return x / (alphaD * dx * dx + x);
  }

  function hermiteAscending(mat, eps, fPeak) {
    const elasticEnd = Math.min(mat.epsC0 * 0.35, (0.32 * mat.fc) / mat.Ec);
    if (eps <= elasticEnd) return mat.Ec * eps;
    const span = Math.max(1e-9, mat.epsC0 - elasticEnd);
    const t = Math.min(1, (eps - elasticEnd) / span);
    const t2 = t * t;
    const t3 = t2 * t;
    const s0 = mat.Ec * elasticEnd;
    const s1 = fPeak;
    const m0 = mat.Ec * span;
    return (2 * t3 - 3 * t2 + 1) * s0 + (t3 - 2 * t2 + t) * m0 + (-2 * t3 + 3 * t2) * s1 + (t3 - t2) * 0;
  }

  function envelopeStress(mat, eps) {
    if (eps <= 0) return 0;
    if (eps < mat.epsC0) return hermiteAscending(mat, eps, mat.fPeak);
    const x = eps / mat.epsC0;
    return guoNormalized(x, mat.alphaA, mat.alphaD) * mat.fPeak;
  }

  function damageFromEnvelope(mat, eps) {
    if (eps <= 1e-10) return 0;
    const sigma = envelopeStress(mat, eps);
    const ratio = clamp(sigma / (mat.Ec * eps), 1e-9, 1);
    return clamp(1 - Math.sqrt(ratio), 0, 0.999);
  }

  function confinementFactor(mu, aspectRatio = 1, dryRatio = 1.32) {
    const m = clamp(mu, 0, 0.6);
    const target = clamp(dryRatio, 1.2, 1.5);
    const aspectRelief = clamp((aspectRatio - 1) / 1.2, 0, 1);
    let base;
    if (m <= 0.02) base = 1.0;
    else if (m < 0.35) {
      const t = (m - 0.02) / (0.35 - 0.02);
      const s = t * t * (3 - 2 * t);
      base = 1.0 + (target - 1.0) * s;
    } else base = target + 0.03 * ((m - 0.35) / 0.25);
    return 1 + (base - 1) * (1 - 0.85 * aspectRelief);
  }

  function sizeStrengthFactor(sizeMm) {
    if (sizeMm === 100) return 1 / 0.95;
    if (sizeMm === 200) return 1 / 1.05;
    return 1;
  }

  function specimenAreaMm2(kind, sizeMm) {
    if (kind === 'cylinder') return (Math.PI * sizeMm * sizeMm) / 4;
    return sizeMm * sizeMm;
  }

  function estimateEcFromFc(fcMPa) {
    return clamp(4700 * Math.sqrt(Math.max(fcMPa, 1)), 18000, 45000);
  }

  function nearestGrade(fc) {
    let best = 'C30';
    let d = Infinity;
    for (const [id, g] of Object.entries(GRADES)) {
      const dd = Math.abs(fc - g.fcu);
      if (dd < d) {
        d = dd;
        best = id;
      }
    }
    return best;
  }

  function buildMaterial(opts) {
    const grade = GRADES[opts.gradeId] || GRADES.C30;
    const kind = opts.kind;
    const sizeMm = opts.sizeMm;
    const heightMm = opts.heightMm;
    const aspect = kind === 'cube' ? 1 : heightMm / sizeMm;
    const mu = opts.mu;
    const dryRatio = 1.32;

    let fc, Ec, epsC0, alphaA, alphaD, fPeak;
    if (opts.fcMPa > 0) {
      const confGuess =
        kind === 'cube'
          ? confinementFactor(mu, aspect, dryRatio)
          : confinementFactor(mu * 0.35, aspect, Math.min(1.15, dryRatio));
      const sizeF = kind === 'cube' ? sizeStrengthFactor(sizeMm) : 1;
      const structural = opts.fcMPa;
      fc = structural / Math.max(confGuess * sizeF, 1e-6);
      Ec = estimateEcFromFc(fc);
      epsC0 = clamp(0.0016 + 0.000012 * fc, 0.0015, 0.0024);
      alphaD = clamp(0.4 + 0.04 * fc, 0.4, 4.5);
      alphaA = clamp((Ec * epsC0) / fc, 1.05, 2.55);
    } else {
      fc = grade.fc;
      Ec = grade.Ec;
      epsC0 = grade.epsC0;
      alphaA = grade.alphaA;
      alphaD = grade.alphaD;
    }

    const conf =
      kind === 'cube'
        ? confinementFactor(mu, aspect, dryRatio)
        : confinementFactor(mu * 0.35, aspect, Math.min(1.15, dryRatio));
    const sizeF = kind === 'cube' ? sizeStrengthFactor(sizeMm) : 1;
    fPeak = fc * conf * sizeF;

    const Lg = kind === 'cube' ? sizeMm : (heightMm || sizeMm * 2) * 0.5;

    return {
      gradeId: opts.gradeId,
      kind,
      sizeMm,
      heightMm: heightMm || (kind === 'cube' ? sizeMm : sizeMm * 2),
      fc,
      Ec,
      epsC0,
      alphaA,
      alphaD,
      fPeak,
      Lg,
      nu0: fc >= 60 ? 0.18 : 0.2,
    };
  }

  function specimenTangentKNPerMm(mat, eps, areaMm2) {
    const dEps = Math.max(2e-6, mat.epsC0 * 0.002);
    const s1 = envelopeStress(mat, Math.max(0, eps));
    const s2 = envelopeStress(mat, Math.max(0, eps) + dEps);
    const dSigma = (s2 - s1) / dEps;
    const L = mat.kind === 'cube' ? mat.sizeMm : mat.Lg;
    return (dSigma * areaMm2) / Math.max(L, 1) / 1000;
  }

  function criticalFrameStiffness(history, areaMm2, Lmm) {
    if (history.length < 8) return { KmCrit: 0, pi: Infinity };
    const eps = history.map((h) => h.epsGauge);
    const sig = history.map((h) => h.stressMPa);
    let peakIdx = 0;
    let peak = -Infinity;
    for (let i = 0; i < sig.length; i++) {
      if (sig[i] > peak) {
        peak = sig[i];
        peakIdx = i;
      }
    }
    const L = Math.max(Lmm, 1e-9);
    let KmCrit = 0;
    for (let i = peakIdx; i < eps.length - 1; i++) {
      const de = eps[i + 1] - eps[i];
      if (de <= 0) continue;
      const Ks = ((areaMm2 / L) * ((sig[i + 1] - sig[i]) / de)) / 1000;
      if (Ks < 0) KmCrit = Math.max(KmCrit, -Ks);
    }
    return { KmCrit };
  }

  function predictRidge(x, predictor) {
    const ridge = predictor.ridge;
    let s = ridge.intercept;
    for (let i = 0; i < x.length; i++) {
      const z = (x[i] - ridge.mean[i]) / ridge.scale[i];
      s += ridge.coef[i] * z;
    }
    return Math.max(0, s);
  }

  function predictRf(x, predictor) {
    const trees = predictor.random_forest_compact?.trees;
    if (!trees?.length) return predictRidge(x, predictor);
    const walk = (tree) => {
      let node = 0;
      for (;;) {
        const l = tree.children_left[node];
        const r = tree.children_right[node];
        if (l === -1 && r === -1) return tree.value[node];
        node = x[tree.feature[node]] <= tree.threshold[node] ? l : r;
      }
    };
    let sum = 0;
    for (const t of trees) sum += walk(t);
    return Math.max(0, sum / trees.length);
  }

  const state = {
    predictor: EMBEDDED_RIDGE,
    predictorSource: 'embedded',
    inputMode: 'mix',
    playing: false,
    speed: 1,
    phase: 'idle',
    snapBack: false,
    epsGauge: 0,
    stressMPa: 0,
    damage: 0,
    crossheadMm: CONTACT_GAP_MM,
    history: [],
    material: null,
    config: {},
    animId: 0,
    lastTs: 0,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => document.querySelectorAll(sel);

  const els = {
    machineCanvas: $('#machineCanvas'),
    machineWrap: $('.machine-canvas-wrap'),
    snapBanner: $('#snapBanner'),
    statusPill: $('#statusPill'),
    stressVal: $('#roStress'),
    loadVal: $('#roLoad'),
    epsVal: $('#roEps'),
    piVal: $('#roPi'),
    mixPanel: $('#mixPanel'),
    directPanel: $('#directPanel'),
    metricsMix: $('#metricsMix'),
    btnPredict: $('#btnPredict'),
    btnPlay: $('#btnPlay'),
    btnPause: $('#btnPause'),
    btnReset: $('#btnReset'),
    btnStep: $('#btnStep'),
    btnExport: $('#btnExport'),
    speed: $('#speed'),
    specimen: $('#specimen'),
    km: $('#km'),
    mu: $('#mu'),
    dispRate: $('#dispRate'),
    fcDirect: $('#fcDirect'),
    gradePreset: $('#gradePreset'),
    charts: {
      ss: $('#chartSS'),
      ld: $('#chartLD'),
      stiff: $('#chartStiff'),
      dmg: $('#chartDmg'),
    },
  };

  function readConfig() {
    const spec = els.specimen.value;
    let kind = 'cube';
    let sizeMm = 150;
    let heightMm = 150;
    if (spec.startsWith('cube-')) {
      sizeMm = Number(spec.split('-')[1]);
      heightMm = sizeMm;
    } else if (spec.startsWith('cyl-')) {
      kind = 'cylinder';
      const [d, h] = spec.slice(4).split('x').map(Number);
      sizeMm = d;
      heightMm = h;
    }

    let fcMPa = 0;
    let gradeId = els.gradePreset.value;
    if (state.inputMode === 'direct') {
      fcMPa = Number(els.fcDirect.value);
      gradeId = nearestGrade(fcMPa);
    } else if (state.fcFromMix != null) {
      fcMPa = state.fcFromMix;
      gradeId = nearestGrade(fcMPa);
    } else {
      fcMPa = GRADES[gradeId].fcu;
    }

    state.config = {
      kind,
      sizeMm,
      heightMm,
      fcMPa: state.inputMode === 'mix' && state.fcFromMix == null ? GRADES[gradeId].fcu : fcMPa,
      gradeId,
      Km: Number(els.km.value),
      mu: Number(els.mu.value),
      dispRateMmMin: Number(els.dispRate.value),
    };
    state.material = buildMaterial({
      kind,
      sizeMm,
      heightMm,
      gradeId,
      fcMPa: state.config.fcMPa,
      mu: state.config.mu,
    });
  }

  function resetSim() {
    readConfig();
    state.epsGauge = 0;
    state.stressMPa = 0;
    state.damage = 0;
    state.crossheadMm = CONTACT_GAP_MM;
    state.history = [];
    state.phase = 'ready';
    state.snapBack = false;
    state.playing = false;
    els.snapBanner.classList.remove('visible');
    els.statusPill.classList.remove('running');
    els.statusPill.textContent = 'STANDBY';
    els.machineWrap.parentElement.classList.remove('machine-loading');
    updateReadouts();
    drawMachine();
    drawCharts();
    els.btnPlay.disabled = false;
    els.btnPause.disabled = true;
  }

  function area() {
    return specimenAreaMm2(state.config.kind, state.config.sizeMm);
  }

  function loadKN() {
    return (state.stressMPa * area()) / 1000;
  }

  function updateCrosshead() {
    const seat = Math.min(0.04, Math.abs(loadKN()) * 0.00002);
    state.crossheadMm =
      CONTACT_GAP_MM +
      Math.abs(state.epsGauge * state.material.Lg) +
      Math.abs(loadKN()) / Math.max(state.config.Km, 1e-9) +
      seat;
  }

  function commitStrain(eps) {
    state.epsGauge = Math.max(0, eps);
    state.stressMPa = envelopeStress(state.material, state.epsGauge);
    state.damage = damageFromEnvelope(state.material, state.epsGauge);
    updateCrosshead();
    const pt = {
      epsGauge: state.epsGauge,
      stressMPa: state.stressMPa,
      loadKN: loadKN(),
      damage: state.damage,
      crossheadMm: state.crossheadMm,
      epsCrosshead: state.crossheadMm / state.material.Lg,
      t: performance.now(),
    };
    const h = state.history;
    if (!h.length || state.epsGauge > h[h.length - 1].epsGauge + 1e-9) {
      h.push(pt);
    } else {
      h[h.length - 1] = pt;
    }
    if (h.length > 4000) h.shift();
  }

  function stability() {
    const mat = state.material;
    const { KmCrit } = criticalFrameStiffness(state.history, area(), mat.Lg);
    const Km = state.config.Km;
    const Ks = specimenTangentKNPerMm(mat, state.epsGauge, area());
    let crit = KmCrit;
    if (crit < 1e-9 && Ks < 0) crit = -Ks;
    const pi = crit > 1e-9 ? Km / crit : Infinity;
    return { KmCrit: crit, pi, Ks };
  }

  function physicsStep(dt) {
    if (state.phase === 'failed' || state.phase === 'idle') return;
    const mat = state.material;
    const Km = Math.max(50, state.config.Km);
    const rateMmS = (state.config.dispRateMmMin / 60) * state.speed;
    const dCross = rateMmS * dt;
    const Ks = specimenTangentKNPerMm(mat, state.epsGauge, area());
    const denom = Km + Ks;

    if (state.phase !== 'snap' && Ks < 0 && denom <= 0) {
      state.phase = 'snap';
      state.snapBack = true;
      els.snapBanner.classList.add('visible');
    }

    if (state.phase === 'snap') {
      const surge = Math.max(0.01, (-Ks / Math.max(Km, 1)) * 0.025);
      commitStrain(state.epsGauge + surge * dt * 80);
      if (state.stressMPa < 0.22 * mat.fPeak) state.phase = 'failed';
      return;
    }

    const dSpecMm = dCross * (Km / Math.max(denom, 1e-3));
    const dEps = dSpecMm / mat.Lg;
    const maxEps = mat.epsC0 * 6;
    if (state.epsGauge >= maxEps) {
      state.phase = 'failed';
      return;
    }
    commitStrain(state.epsGauge + Math.max(0, dEps));
    if (state.stressMPa < 0.15 * mat.fPeak && state.epsGauge > mat.epsC0 * 1.2) {
      state.phase = 'failed';
    }
  }

  function updateReadouts() {
    const st = stability();
    els.stressVal.textContent = state.stressMPa.toFixed(2);
    els.loadVal.textContent = loadKN().toFixed(1);
    els.epsVal.textContent = (state.epsGauge * 1e6).toFixed(0);
    els.piVal.textContent = Number.isFinite(st.pi) && st.pi < 100 ? st.pi.toFixed(2) : '∞';
    if (st.KmCrit > 1e-9 && st.pi < 1) els.snapBanner.classList.add('visible');
  }

  function poissonNu() {
    const r = state.stressMPa / Math.max(state.material.fPeak, 1);
    return r > 0.7 ? 0.42 : state.material.nu0;
  }

  function drawMachine() {
    const canvas = els.machineCanvas;
    const wrap = els.machineWrap;
    const dpr = window.devicePixelRatio || 1;
    const w = wrap.clientWidth;
    const h = Math.max(400, wrap.clientHeight);
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    canvas.style.height = `${h}px`;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cx = w * 0.5;
    const floorY = h * 0.88;
    const frameH = h * 0.72;
    const colW = 14;

    const gradBg = ctx.createLinearGradient(0, 0, 0, h);
    gradBg.addColorStop(0, '#343b44');
    gradBg.addColorStop(1, '#1a1e24');
    ctx.fillStyle = gradBg;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = '#6b7680';
    ctx.lineWidth = 2;
    ctx.fillStyle = '#4a525a';
    const leftX = cx - w * 0.22;
    const rightX = cx + w * 0.22;
    ctx.fillRect(leftX - colW / 2, floorY - frameH, colW, frameH);
    ctx.fillRect(rightX - colW / 2, floorY - frameH, colW, frameH);
    ctx.strokeRect(leftX - colW / 2, floorY - frameH, colW, frameH);
    ctx.strokeRect(rightX - colW / 2, floorY - frameH, colW, frameH);

    const lowerPlatenY = floorY - 28;
    const spec = state.material;
    const kind = state.config.kind;
    const damage = state.damage;
    const axialDisp = state.epsGauge * spec.Lg;
    const nu = poissonNu();
    const latStrain = nu * state.epsGauge;
    // Display amplification so sub-millimetre LVDT motion is visible on canvas.
    const peakEps = Math.max(spec.epsC0, 1e-6);
    const visualTravel = Math.min(h * 0.12, (state.epsGauge / peakEps) * h * 0.1 + axialDisp * 40);

    const specPixelH = kind === 'cube' ? h * 0.14 : h * 0.22;
    const specPixelW =
      kind === 'cube' ? specPixelH : specPixelH * (state.config.sizeMm / state.config.heightMm);

    const upperPlatenY = lowerPlatenY - specPixelH - visualTravel;

    ctx.fillStyle = '#707980';
    ctx.fillRect(cx - w * 0.18, lowerPlatenY, w * 0.36, 10);
    ctx.fillRect(cx - w * 0.18, upperPlatenY, w * 0.36, 10);

    const rodTop = floorY - frameH + 20;
    const crossY = upperPlatenY - 18;
    ctx.strokeStyle = '#8b959e';
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(cx, rodTop);
    ctx.lineTo(cx, crossY);
    ctx.stroke();

    ctx.fillStyle = '#c45c26';
    ctx.fillRect(cx - 35, crossY - 12, 70, 22);
    ctx.fillStyle = '#9aa3ab';
    ctx.font = '10px IBM Plex Sans';
    ctx.fillStyle = '#d0d5da';
    ctx.fillText('Load cell', cx - 28, crossY + 2);

    const sx = cx - specPixelW / 2;
    const sy = upperPlatenY + 10;
    const sw = specPixelW * (1 + latStrain * 40);
    const sh = Math.max(12, specPixelH - visualTravel * 0.85);

    ctx.fillStyle = `rgb(${160 - damage * 40}, ${165 - damage * 30}, ${170 - damage * 25})`;
    if (kind === 'cube') {
      ctx.fillRect(sx - (sw - specPixelW) / 2, sy, sw, Math.max(8, sh));
    } else {
      const rx = sw / 2;
      const ry = Math.max(8, sh) / 2;
      ctx.beginPath();
      ctx.ellipse(cx, sy + ry, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
    }

    if (damage > 0.15) {
      ctx.strokeStyle = `rgba(30, 30, 35, ${0.4 + damage * 0.5})`;
      ctx.lineWidth = 1 + damage;
      const cracks = 4 + Math.floor(damage * 8);
      for (let i = 0; i < cracks; i++) {
        const t = i / cracks;
        ctx.beginPath();
        ctx.moveTo(cx + (t - 0.5) * sw * 0.8, sy);
        ctx.lineTo(cx + (0.5 - t) * sw * 0.4, sy + sh);
        ctx.stroke();
      }
    }

    drawLvdt(ctx, leftX + 40, sy + sh * 0.3, axialDisp);
    drawLvdt(ctx, rightX - 40, sy + sh * 0.3, axialDisp);
  }

  function drawLvdt(ctx, x, y, disp) {
    ctx.strokeStyle = '#d4a017';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y - 30);
    ctx.lineTo(x, y + 30);
    ctx.stroke();
    ctx.fillStyle = '#d4a017';
    ctx.fillRect(x - 4, y + disp * 2 - 4, 8, 8);
  }

  function drawCharts() {
    const h = state.history;
    if (h.length < 2) {
      for (const c of Object.values(els.charts)) {
        const ctx = c.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        c.width = c.clientWidth * dpr;
        c.height = c.clientHeight * dpr;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, c.clientWidth, c.clientHeight);
        ctx.fillStyle = '#5c6670';
        ctx.font = '11px IBM Plex Sans';
        ctx.fillText('—', 8, 20);
      }
      return;
    }

    const eps = h.map((p) => p.epsGauge);
    const sig = h.map((p) => p.stressMPa);
    const load = h.map((p) => p.loadKN);
    const disp = h.map((p) => p.crossheadMm);
    const dmg = h.map((p) => p.damage);
    const epsCh = h.map((p) => p.epsCrosshead);

    const st = stability();

    plotDualStrainChart(els.charts.ss, eps.map((e) => e * 1e6), epsCh.map((e) => e * 1e6), sig);
    plotChart(els.charts.ld, disp, load, { xLabel: 'δ (mm)', yLabel: 'F (kN)' });

    const KsArr = [];
    const piArr = [];
    const mat = state.material;
    for (let i = 0; i < h.length; i++) {
      KsArr.push(specimenTangentKNPerMm(mat, eps[i], area()));
      const sub = h.slice(0, i + 1);
      const { KmCrit } = criticalFrameStiffness(sub, area(), mat.Lg);
      const crit = KmCrit > 1e-9 ? KmCrit : 0;
      piArr.push(crit > 0 ? state.config.Km / crit : NaN);
    }
    plotStiffPiChart(els.charts.stiff, eps.map((e) => e * 1e6), KsArr, piArr, st.KmCrit);
    plotChart(els.charts.dmg, eps.map((e) => e * 1e6), dmg, { xLabel: 'ε (με)', yLabel: 'D' });
  }

  function plotDualStrainChart(canvas, xs1, xs2, stress) {
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 36, r: 8, t: 8, b: 22 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const xMin = Math.min(...xs1, ...xs2);
    const xMax = Math.max(...xs1, ...xs2);
    const yMin = 0;
    const yMax = Math.max(...stress) * 1.05;
    const xScale = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
    const yScale = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin || 1)) * ph;
    ctx.strokeStyle = '#3d454d';
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    const drawSeries = (xs, color, dash) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      for (let i = 0; i < xs.length; i++) {
        const px = xScale(xs[i]);
        const py = yScale(stress[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    };
    drawSeries(xs1, '#c45c26', []);
    drawSeries(xs2, '#5c9ead', [4, 3]);
    ctx.fillStyle = '#8b959e';
    ctx.font = '9px IBM Plex Sans';
    ctx.fillText('σ–ε  LVDT / crosshead (με)', pad.l, H - 4);
    ctx.save();
    ctx.translate(10, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('σ (MPa)', 0, 0);
    ctx.restore();
    ctx.font = '8px IBM Plex Sans';
    ctx.fillStyle = '#c45c26';
    ctx.fillText('● LVDT ε', pad.l + pw - 72, pad.t + 10);
    ctx.fillStyle = '#5c9ead';
    ctx.fillText('● δ/L ε', pad.l + pw - 72, pad.t + 20);
  }

  function plotStiffPiChart(canvas, xs, KsArr, piArr, KmCrit) {
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const pad = { l: 36, r: 32, t: 8, b: 22 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const yKsMin = Math.min(...KsArr.filter(Number.isFinite), 0);
    const yKsMax = Math.max(...KsArr.filter(Number.isFinite), 1);
    const piFinite = piArr.filter((p) => Number.isFinite(p) && p < 20);
    const yPiMax = piFinite.length ? Math.max(...piFinite, 1.2) : 2;
    const xScale = (x) => pad.l + ((x - xMin) / (xMax - xMin || 1)) * pw;
    const yKs = (y) => pad.t + ph - ((y - yKsMin) / (yKsMax - yKsMin || 1)) * ph;
    const yPi = (p) => pad.t + ph - (p / yPiMax) * ph;
    ctx.strokeStyle = '#3d454d';
    ctx.strokeRect(pad.l, pad.t, pw, ph);
    ctx.strokeStyle = '#c45c26';
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(KsArr[i])) continue;
      const px = xScale(xs[i]);
      const py = yKs(KsArr[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.strokeStyle = '#7fd4b0';
    ctx.setLineDash([3, 2]);
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(piArr[i])) continue;
      const px = xScale(xs[i]);
      const py = yPi(Math.min(piArr[i], yPiMax));
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.setLineDash([]);
    if (KmCrit > 1e-9) {
      const hy = yKs(-KmCrit);
      ctx.strokeStyle = '#d4a017';
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, hy);
      ctx.lineTo(pad.l + pw, hy);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    const pi1 = yPi(1);
    ctx.strokeStyle = 'rgba(212, 160, 23, 0.5)';
    ctx.beginPath();
    ctx.moveTo(pad.l, pi1);
    ctx.lineTo(pad.l + pw, pi1);
    ctx.stroke();
    ctx.fillStyle = '#8b959e';
    ctx.font = '8px IBM Plex Sans';
    ctx.fillText('K_s', pad.l + 2, pad.t + 10);
    ctx.fillStyle = '#7fd4b0';
    ctx.fillText('Π', pad.l + pw + 4, pad.t + 10);
    ctx.fillText('ε (με)', pad.l, H - 4);
  }

  function plotChart(canvas, xs, ys, opts) {
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.clientWidth;
    const H = canvas.clientHeight;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 36, r: 8, t: 8, b: 22 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    let xMin = Math.min(...xs);
    let xMax = Math.max(...xs);
    let yMin = Math.min(...ys.filter(Number.isFinite));
    let yMax = Math.max(...ys.filter(Number.isFinite));
    if (xMax - xMin < 1e-9) xMax = xMin + 1;
    if (yMax - yMin < 1e-9) yMax = yMin + 1;
    yMin = Math.min(yMin, 0);

    const xScale = (x) => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const yScale = (y) => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

    ctx.strokeStyle = '#3d454d';
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.strokeStyle = '#c45c26';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      if (!Number.isFinite(ys[i])) continue;
      const px = xScale(xs[i]);
      const py = yScale(ys[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    if (opts.hLine != null && Number.isFinite(opts.hLine)) {
      const hy = yScale(opts.hLine);
      ctx.strokeStyle = '#d4a017';
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.l, hy);
      ctx.lineTo(pad.l + pw, hy);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.fillStyle = '#8b959e';
    ctx.font = '9px IBM Plex Sans';
    ctx.fillText(opts.xLabel || '', pad.l, H - 4);
    ctx.save();
    ctx.translate(10, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(opts.yLabel || '', 0, 0);
    ctx.restore();
  }

  function tick(ts) {
    if (!state.lastTs) state.lastTs = ts;
    const dt = Math.min(0.05, (ts - state.lastTs) / 1000);
    state.lastTs = ts;
    if (state.playing && state.phase !== 'failed') {
      state.phase = state.phase === 'ready' ? 'loading' : state.phase;
      els.machineWrap.parentElement.classList.add('machine-loading');
      els.statusPill.classList.add('running');
      els.statusPill.textContent = 'RUNNING';
      physicsStep(dt);
      if (state.phase === 'failed') {
        state.playing = false;
        els.btnPlay.disabled = false;
        els.btnPause.disabled = true;
        els.machineWrap.parentElement.classList.remove('machine-loading');
        els.statusPill.classList.remove('running');
        els.statusPill.textContent = 'STANDBY';
      }
    }
    updateReadouts();
    drawMachine();
    drawCharts();
    state.animId = requestAnimationFrame(tick);
  }

  function exportCsv() {
    const rows = [
      'eps_lvdt,eps_crosshead,stress_MPa,load_kN,damage,crosshead_mm,Km_kN_mm,mu',
    ];
    for (const p of state.history) {
      rows.push(
        [
          p.epsGauge,
          p.epsCrosshead,
          p.stressMPa,
          p.loadKN,
          p.damage,
          p.crossheadMm,
          state.config.Km,
          state.config.mu,
        ].join(','),
      );
    }
    const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'virtual_utm_curve.csv';
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function updateMetricsDisplay() {
    const ho = state.predictor.ridge?.held_out;
    if (!ho) return;
    els.metricsMix.innerHTML = [
      `<span>RMSE <b>${ho.RMSE.toFixed(2)}</b> MPa</span>`,
      `<span>MAE <b>${ho.MAE.toFixed(2)}</b></span>`,
      `<span>R² <b>${ho.R2.toFixed(3)}</b></span>`,
      `<span>MAPE <b>${ho.MAPE_pct.toFixed(1)}%</b></span>`,
      `<span>数据源: ${state.predictorSource}</span>`,
    ].join('');
  }

  async function loadPredictor() {
    try {
      const res = await fetch('./yehMixPredictor.json');
      if (!res.ok) throw new Error(String(res.status));
      state.predictor = await res.json();
      state.predictorSource = 'yehMixPredictor.json';
    } catch {
      state.predictor = EMBEDDED_RIDGE;
      state.predictorSource = 'embedded ridge fallback';
    }
    updateMetricsDisplay();
  }

  function readMixVector() {
    return [
      Number($('#mixCement').value),
      Number($('#mixSlag').value),
      Number($('#mixFlyAsh').value),
      Number($('#mixWater').value),
      Number($('#mixSp').value),
      Number($('#mixCoarse').value),
      Number($('#mixFine').value),
      Number($('#mixAge').value),
    ];
  }

  function bindUi() {
    $$('.mode-toggle button').forEach((btn) => {
      btn.addEventListener('click', () => {
        $$('.mode-toggle button').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state.inputMode = btn.dataset.mode;
        els.mixPanel.classList.toggle('hidden', state.inputMode !== 'mix');
        els.directPanel.classList.toggle('hidden', state.inputMode !== 'direct');
        resetSim();
      });
    });

    els.btnPredict.addEventListener('click', () => {
      const x = readMixVector();
      const model = state.predictor.random_forest_compact ? 'rf' : 'ridge';
      state.fcFromMix = model === 'rf' ? predictRf(x, state.predictor) : predictRidge(x, state.predictor);
      $('#mixFcResult').textContent = `预测 f_c = ${state.fcFromMix.toFixed(1)} MPa`;
      const ho =
        model === 'rf' && state.predictor.random_forest_compact?.held_out
          ? state.predictor.random_forest_compact.held_out
          : state.predictor.ridge.held_out;
      if (ho) {
        els.metricsMix.innerHTML = [
          `<span>RMSE <b>${ho.RMSE.toFixed(2)}</b> MPa</span>`,
          `<span>MAE <b>${ho.MAE.toFixed(2)}</b></span>`,
          `<span>R² <b>${ho.R2.toFixed(3)}</b></span>`,
          `<span>MAPE <b>${ho.MAPE_pct.toFixed(1)}%</b></span>`,
          `<span>模型: ${model}</span>`,
        ].join('');
      }
      resetSim();
    });

    els.gradePreset.addEventListener('change', () => {
      const g = GRADES[els.gradePreset.value];
      els.fcDirect.value = g.fcu;
    });

    els.fcDirect.addEventListener('input', () => {
      if (state.inputMode === 'direct') resetSim();
    });

    ['specimen', 'km', 'mu', 'dispRate'].forEach((id) => {
      $(`#${id}`).addEventListener('change', () => resetSim());
    });

    els.btnPlay.addEventListener('click', () => {
      readConfig();
      state.playing = true;
      state.phase = 'loading';
      els.btnPlay.disabled = true;
      els.btnPause.disabled = false;
    });

    els.btnPause.addEventListener('click', () => {
      state.playing = false;
      els.btnPlay.disabled = false;
      els.btnPause.disabled = true;
      els.machineWrap.parentElement.classList.remove('machine-loading');
      els.statusPill.classList.remove('running');
      els.statusPill.textContent = 'STANDBY';
    });

    els.btnReset.addEventListener('click', resetSim);

    els.btnStep.addEventListener('click', () => {
      readConfig();
      state.phase = 'loading';
      physicsStep(1 / 30);
      updateReadouts();
      drawMachine();
      drawCharts();
    });

    els.speed.addEventListener('input', () => {
      state.speed = Number(els.speed.value);
    });

    els.btnExport.addEventListener('click', exportCsv);

    window.addEventListener('resize', () => {
      drawMachine();
      drawCharts();
    });
  }

  async function init() {
    await loadPredictor();
    bindUi();
    els.fcDirect.value = GRADES.C30.fcu;
    const x0 = readMixVector();
    const useRf = Boolean(state.predictor.random_forest_compact);
    state.fcFromMix = useRf ? predictRf(x0, state.predictor) : predictRidge(x0, state.predictor);
    $('#mixFcResult').textContent = `预测 f_c = ${state.fcFromMix.toFixed(1)} MPa`;
    resetSim();
    state.animId = requestAnimationFrame(tick);
  }

  init();
})();