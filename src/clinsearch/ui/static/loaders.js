/* ==========================================================================
   ClinSearch loading animations.
   Each loader draws on one canvas while a question is in flight. They read
   the theme's colours, pause when hidden, and draw one still frame when the
   person prefers reduced motion.
   ========================================================================== */
(function () {
  'use strict';

  const reduceMotion = window.matchMedia
    ? window.matchMedia('(prefers-reduced-motion: reduce)')
    : { matches: false };

  const TAU = Math.PI * 2;

  function css(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function rgb(hex) {
    const clean = hex.replace('#', '');
    const full = clean.length === 3 ? clean.split('').map(function (c) { return c + c; }).join('') : clean;
    const n = parseInt(full, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }

  function col(c, a) {
    return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + Math.max(0, Math.min(1, a)).toFixed(3) + ')';
  }

  function palette() {
    return {
      primary: rgb(css('--primary', '#0b5d7b')),
      green: rgb(css('--helix-b', '#0f9a52')),
      red: rgb(css('--accent', '#c8223f')),
      text: rgb(css('--text', '#0e1424')),
      dim: rgb(css('--text-dim', '#5b6579')),
      border: rgb(css('--border', '#dde2ec')),
      bg: rgb(css('--bg', '#f4f6fa')),
      strength: parseFloat(css('--helix-strength', '1')) || 1,
      weight: parseFloat(css('--helix-weight', '1')) || 1,
      spectrum: ['#e0352b', '#f08a24', '#e2b714', '#4cae4f', '#1f8fb3', '#3a4fb8'].map(rgb),
    };
  }

  // Seeded random so layouts are stable between frames and screenshots.
  function rng(seed) {
    let s = seed >>> 0;
    return function () {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  // ---------------------------------------------------------------------------
  // 1. Helix braid: three double helices twisting along drifting splines.
  // ---------------------------------------------------------------------------
  function helices(ctx, w, h, t, p) {
    const count = 3;
    const r = Math.min(16, h * 0.1);
    const step = 4;
    for (let k = 0; k < count; k++) {
      const segs = [];
      for (let x = -10; x <= w + 10; x += step) {
        const u = x / w;
        const cy = h / 2 + Math.sin(u * 5.2 + t * 1.1 + k * 2.09) * h * 0.24 * Math.sin(Math.PI * Math.min(1, Math.max(0, u)) + 0.35);
        const th = x * 0.045 - t * 3.2 + k * 1.7;
        segs.push({ x: x, a: cy + Math.cos(th) * r, b: cy - Math.cos(th) * r, za: Math.sin(th), cy: cy });
      }
      const edge = function (x) { return Math.min(1, Math.min(x, w - x) / (w * 0.12)); };
      for (let i = 1; i < segs.length; i++) {
        const s0 = segs[i - 1];
        const s1 = segs[i];
        const fade = Math.max(0, edge(s1.x));
        // back strand first, front strand on top
        const front = s1.za > 0;
        const order = front ? [['b', -1], ['a', 1]] : [['a', 1], ['b', -1]];
        order.forEach(function (o) {
          const z = o[1] * s1.za;
          ctx.strokeStyle = col(o[0] === 'a' ? p.primary : p.green, (0.35 + 0.55 * (z + 1) / 2) * fade * p.strength);
          ctx.lineWidth = (1.4 + 1.6 * (z + 1) / 2) * p.weight;
          ctx.beginPath();
          ctx.moveTo(s0.x, s0[o[0]]);
          ctx.lineTo(s1.x, s1[o[0]]);
          ctx.stroke();
        });
        if (i % 4 === 0) {
          ctx.strokeStyle = col(i % 8 === 0 ? p.primary : p.green, 0.28 * fade * p.strength);
          ctx.lineWidth = 1.2 * p.weight;
          ctx.beginPath();
          ctx.moveTo(s1.x, s1.a);
          ctx.lineTo(s1.x, s1.b);
          ctx.stroke();
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // 2. Blood flow: red cells tumble through a vessel, surging with each beat.
  // ---------------------------------------------------------------------------
  const flowCells = (function () {
    const r = rng(7);
    const list = [];
    for (let i = 0; i < 46; i++) {
      list.push({ u: r(), lane: r() * 2 - 1, spin: r() * TAU, rate: 0.6 + r() * 0.8, size: 0.85 + r() * 0.3, white: i % 15 === 3 });
    }
    return list;
  })();

  function beat(t) {
    // integral of a pulsed speed: steady drift plus a surge per heartbeat
    const bpm = 1.15;
    const phase = t * bpm;
    const whole = Math.floor(phase);
    const frac = phase - whole;
    const surge = function (f) { return f < 0.35 ? (f / 0.35) - Math.sin((f / 0.35) * TAU) / TAU : 1; };
    return t * 0.06 + (whole + surge(frac)) * 0.1;
  }

  function vesselY(u, w, h, t) {
    return h / 2 + Math.sin(u * 4.4 + 0.6) * h * 0.14;
  }

  function bloodflow(ctx, w, h, t, p) {
    const radius = h * 0.26;
    const pulse = 1 + 0.04 * Math.max(0, Math.sin(t * 1.15 * TAU)) ** 6;
    // vessel walls
    ['top', 'bottom'].forEach(function (side) {
      ctx.beginPath();
      for (let x = 0; x <= w; x += 6) {
        const y = vesselY(x / w, w, h, t) + (side === 'top' ? -1 : 1) * radius * pulse;
        if (x === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = col(p.red, 0.35 * p.strength);
      ctx.lineWidth = 2 * p.weight;
      ctx.stroke();
    });
    // plasma tint
    ctx.beginPath();
    for (let x = 0; x <= w; x += 6) ctx.lineTo(x, vesselY(x / w, w, h, t) - radius * pulse);
    for (let x = w; x >= 0; x -= 6) ctx.lineTo(x, vesselY(x / w, w, h, t) + radius * pulse);
    ctx.closePath();
    ctx.fillStyle = col(p.red, 0.05);
    ctx.fill();

    const travel = beat(t);
    flowCells.forEach(function (c) {
      // cells in the middle of the vessel move faster (laminar flow)
      const laneSpeed = 1.25 - 0.55 * c.lane * c.lane;
      const u = ((c.u + travel * laneSpeed) % 1.1) - 0.05;
      const x = u * w;
      const y = vesselY(u, w, h, t) + c.lane * radius * 0.72;
      const slope = (vesselY(u + 0.01, w, h, t) - vesselY(u - 0.01, w, h, t)) / (0.02 * w);
      const s = Math.min(11, h * 0.065) * c.size;
      const tumble = Math.cos(c.spin + t * c.rate * 2.4);
      const fade = Math.min(1, Math.min(x, w - x) / (w * 0.06));
      if (fade <= 0) return;
      ctx.save();
      ctx.translate(x, y);
      ctx.rotate(Math.atan(slope) + c.lane * 0.4);
      ctx.scale(1, 0.35 + 0.65 * Math.abs(tumble));
      if (c.white) {
        ctx.fillStyle = col(p.dim, 0.35 * fade);
        ctx.beginPath(); ctx.arc(0, 0, s * 1.15, 0, TAU); ctx.fill();
        ctx.fillStyle = col(p.primary, 0.45 * fade);
        ctx.beginPath(); ctx.arc(s * 0.2, 0, s * 0.5, 0, TAU); ctx.fill();
      } else {
        ctx.fillStyle = col(p.red, 0.85 * fade);
        ctx.beginPath(); ctx.arc(0, 0, s, 0, TAU); ctx.fill();
        // biconcave centre
        ctx.fillStyle = col(p.bg, 0.35 * fade);
        ctx.beginPath(); ctx.arc(0, 0, s * 0.45, 0, TAU); ctx.fill();
      }
      ctx.restore();
    });
  }

  // ---------------------------------------------------------------------------
  // 3. Pulse trace: a monitor sweep that writes an ECG, fading behind the pen.
  // ---------------------------------------------------------------------------
  function ecg(u) {
    // one heartbeat on [0, 1): P wave, QRS complex, T wave
    const g = function (c, wdt, a) { return a * Math.exp(-Math.pow((u - c) / wdt, 2)); };
    return g(0.18, 0.035, 0.12) - g(0.36, 0.012, 0.14) + g(0.4, 0.014, 1) - g(0.44, 0.014, 0.28) + g(0.66, 0.06, 0.22);
  }

  function pulse(ctx, w, h, t, p) {
    const period = 1.2;
    const sweep = 3.2; // seconds per screen
    const head = ((t / sweep) % 1) * w;
    const base = h * 0.62;
    const amp = h * 0.42;
    // grid
    ctx.strokeStyle = col(p.border, 0.9);
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 24) { ctx.beginPath(); ctx.moveTo(x + 0.5, 0); ctx.lineTo(x + 0.5, h); ctx.stroke(); }
    for (let y = 0; y < h; y += 24) { ctx.beginPath(); ctx.moveTo(0, y + 0.5); ctx.lineTo(w, y + 0.5); ctx.stroke(); }
    // trace
    const pxPerSec = w / sweep;
    let prev = null;
    for (let x = 0; x < w; x += 2) {
      const behind = (head - x + w) % w; // px since the pen passed
      if (behind > w * 0.92) { prev = null; continue; }
      const secAgo = behind / pxPerSec;
      const ts = t - secAgo;
      const y = base - ecg(((ts / period) % 1 + 1) % 1) * amp;
      const a = Math.pow(1 - behind / (w * 0.92), 1.4);
      if (prev) {
        ctx.strokeStyle = col(p.green, a * p.strength);
        ctx.lineWidth = 2.2 * p.weight;
        ctx.beginPath(); ctx.moveTo(prev[0], prev[1]); ctx.lineTo(x, y); ctx.stroke();
      }
      prev = [x, y];
    }
    // pen
    const yh = base - ecg((((t / period) % 1) + 1) % 1) * amp;
    ctx.fillStyle = col(p.green, 1);
    ctx.shadowColor = col(p.green, 0.8);
    ctx.shadowBlur = 12;
    ctx.beginPath(); ctx.arc(head, yh, 3.5, 0, TAU); ctx.fill();
    ctx.shadowBlur = 0;
  }

  // ---------------------------------------------------------------------------
  // 4. Centrifuge: a rotor of sample tubes spins up, holds, and slows.
  // ---------------------------------------------------------------------------
  function rotorAngle(t) {
    // speed profile over a 5s cycle: ramp up, hold, ramp down; integrate it
    const cycle = 5;
    const n = Math.floor(t / cycle);
    const f = t - n * cycle;
    const spin = function (x) {
      // integral of speed(x) where speed ramps 0..1 over 1.2s, holds, ramps down over 1.2s
      const up = 1.2; const down = 1.2; const hold = cycle - up - down; const vmax = 9;
      if (x < up) return vmax * x * x / (2 * up);
      if (x < up + hold) return vmax * (up / 2 + (x - up));
      const d = x - up - hold;
      return vmax * (up / 2 + hold + d - d * d / (2 * down));
    };
    return n * spin(cycle) + spin(f);
  }

  function centrifuge(ctx, w, h, t, p) {
    const cx = w / 2;
    const cy = h / 2;
    const R = Math.min(h * 0.42, 90);
    // bowl
    ctx.strokeStyle = col(p.dim, 0.35);
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(cx, cy, R * 1.12, 0, TAU); ctx.stroke();
    const angle = rotorAngle(t);
    const tubes = 8;
    // motion trail: draw a few ghost copies behind
    const ghosts = 6;
    for (let g = ghosts; g >= 0; g--) {
      const a0 = angle - g * 0.06 * Math.min(1, (rotorAngle(t) - rotorAngle(t - 0.05)) * 2);
      const alpha = g === 0 ? 1 : 0.12 * (1 - g / (ghosts + 1));
      for (let i = 0; i < tubes; i++) {
        const a = a0 + (i / tubes) * TAU;
        const x = cx + Math.cos(a) * R * 0.7;
        const y = cy + Math.sin(a) * R * 0.7;
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(a);
        const len = R * 0.42; const wd = R * 0.16;
        ctx.fillStyle = col(p.bg, alpha);
        ctx.strokeStyle = col(p.primary, 0.9 * alpha * p.strength);
        ctx.lineWidth = 1.6 * p.weight;
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(-len / 2, -wd / 2, len, wd, wd / 2) : ctx.rect(-len / 2, -wd / 2, len, wd);
        ctx.fill(); ctx.stroke();
        // sample: pellet at the outer end, supernatant tinted
        const c = i % 2 === 0 ? p.red : p.green;
        ctx.fillStyle = col(c, 0.85 * alpha);
        ctx.beginPath(); ctx.arc(len / 2 - wd / 2, 0, wd * 0.32, 0, TAU); ctx.fill();
        ctx.fillStyle = col(c, 0.22 * alpha);
        ctx.fillRect(-len * 0.1, -wd * 0.3, len * 0.45, wd * 0.6);
        ctx.restore();
      }
    }
    // hub
    ctx.fillStyle = col(p.primary, 0.9);
    ctx.beginPath(); ctx.arc(cx, cy, R * 0.12, 0, TAU); ctx.fill();
  }

  // ---------------------------------------------------------------------------
  // 5. Cell division: one cell lines up its chromosomes, pinches, and splits.
  // ---------------------------------------------------------------------------
  function mitosis(ctx, w, h, t, p) {
    const cycle = 4.2;
    const f = (t % cycle) / cycle;
    const ease = function (x) { return x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x); };
    const R = Math.min(h * 0.32, 60);
    const cx = w / 2;
    const cy = h / 2;
    const split = ease((f - 0.35) / 0.45); // 0 → 1 separation
    const d = split * R * 1.15;
    const neck = R * (1 - 0.98 * split);
    const fadeIn = ease(f / 0.08) * (1 - ease((f - 0.92) / 0.08));

    // membrane: two lobes joined by a pinching neck
    ctx.save();
    ctx.globalAlpha = fadeIn;
    ctx.beginPath();
    const steps = 120;
    for (let i = 0; i <= steps; i++) {
      const a = (i / steps) * TAU;
      const ux = Math.cos(a);
      const uy = Math.sin(a);
      // radius shrinks near the equator (x ~ 0) as the furrow deepens
      const lobe = R * (1 - 0.15 * split);
      const x = ux * (lobe + d);
      const pinch = 1 - (1 - neck / R) * Math.exp(-Math.pow(x / (R * 0.55), 2));
      const y = uy * lobe * pinch;
      if (i === 0) ctx.moveTo(cx + x, cy + y); else ctx.lineTo(cx + x, cy + y);
    }
    ctx.closePath();
    ctx.fillStyle = col(p.primary, 0.08);
    ctx.fill();
    ctx.strokeStyle = col(p.primary, 0.85 * p.strength);
    ctx.lineWidth = 2 * p.weight;
    ctx.stroke();

    // chromosomes: scattered → metaphase plate → pulled to the poles
    const r = rng(11);
    const align = ease(f / 0.3);
    for (let i = 0; i < 8; i++) {
      const sx = (r() - 0.5) * R * 1.1;
      const sy = (r() - 0.5) * R * 1.1;
      const plateY = ((i % 4) - 1.5) * R * 0.22;
      const side = i < 4 ? -1 : 1;
      const px = sx + (side * 4 - sx) * align + side * split * (d + R * 0.35);
      const py = sy + (plateY - sy) * align;
      ctx.strokeStyle = col(i % 2 ? p.red : p.green, 0.9);
      ctx.lineWidth = 3.2 * p.weight;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(cx + px - 5, cy + py - 3);
      ctx.lineTo(cx + px + 5, cy + py + 3);
      ctx.stroke();
    }
    // spindle fibres during anaphase
    if (split > 0.02 && split < 0.95) {
      ctx.strokeStyle = col(p.dim, 0.25 * (1 - split));
      ctx.lineWidth = 1;
      for (let i = -3; i <= 3; i++) {
        ctx.beginPath();
        ctx.moveTo(cx - d - R * 0.6, cy);
        ctx.quadraticCurveTo(cx, cy + i * R * 0.12, cx + d + R * 0.6, cy);
        ctx.stroke();
      }
    }
    ctx.restore();
  }

  // ---------------------------------------------------------------------------
  // 6. Neurons: signals hop across a small network, lighting each cell.
  // ---------------------------------------------------------------------------
  function network(w, h) {
    const r = rng(23);
    const nodes = [];
    const cols = Math.max(5, Math.round(w / 110));
    for (let i = 0; i < cols * 2; i++) {
      const c = i % cols;
      nodes.push({ x: (c + 0.5 + (r() - 0.5) * 0.5) * (w / cols), y: h * (0.25 + 0.5 * (i < cols ? 0 : 1)) + (r() - 0.5) * h * 0.28 });
    }
    const edges = [];
    nodes.forEach(function (n, i) {
      nodes.forEach(function (m, j) {
        if (j <= i) return;
        const dist = Math.hypot(n.x - m.x, n.y - m.y);
        if (dist < (w / cols) * 1.45) edges.push([i, j, dist]);
      });
    });
    return { nodes: nodes, edges: edges };
  }
  let netCache = null;

  function neurons(ctx, w, h, t, p) {
    if (!netCache || netCache.w !== w || netCache.h !== h) netCache = { w: w, h: h, net: network(w, h) };
    const net = netCache.net;
    const speed = 260; // px per second
    // a wave starts at the left every 2.4s; arrival time ~ x distance
    const period = 2.4;
    const phase = t % period;
    net.edges.forEach(function (e) {
      const a = net.nodes[e[0]];
      const b = net.nodes[e[1]];
      ctx.strokeStyle = col(p.dim, 0.22);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      const mx = (a.x + b.x) / 2;
      const my = (a.y + b.y) / 2 - 10;
      ctx.moveTo(a.x, a.y); ctx.quadraticCurveTo(mx, my, b.x, b.y); ctx.stroke();
      // signal dot travelling from the earlier node to the later one
      const from = a.x < b.x ? a : b;
      const to = a.x < b.x ? b : a;
      const start = from.x / speed;
      const dur = Math.abs(to.x - from.x) / speed + 0.05;
      const k = (phase - start) / dur;
      if (k > 0 && k < 1) {
        const u = from === a ? k : 1 - k;
        const x = (1 - u) * (1 - u) * a.x + 2 * (1 - u) * u * mx + u * u * b.x;
        const y = (1 - u) * (1 - u) * a.y + 2 * (1 - u) * u * my + u * u * b.y;
        ctx.fillStyle = col(p.green, 0.95);
        ctx.shadowColor = col(p.green, 0.9);
        ctx.shadowBlur = 10;
        ctx.beginPath(); ctx.arc(x, y, 2.6 * p.weight, 0, TAU); ctx.fill();
        ctx.shadowBlur = 0;
      }
    });
    net.nodes.forEach(function (n) {
      const since = phase - n.x / speed;
      const glow = since > 0 ? Math.exp(-since * 3.2) : 0;
      ctx.fillStyle = col(p.primary, 0.35 + 0.65 * glow);
      if (glow > 0.05) { ctx.shadowColor = col(p.primary, glow); ctx.shadowBlur = 16 * glow; }
      ctx.beginPath(); ctx.arc(n.x, n.y, (5 + 3 * glow) * p.weight, 0, TAU); ctx.fill();
      ctx.shadowBlur = 0;
    });
  }

  // ---------------------------------------------------------------------------
  // 7. Assay plate: wells read out one by one, tinted like an indicator strip.
  // ---------------------------------------------------------------------------
  function plate(ctx, w, h, t, p) {
    const rows = 6;
    const cols = Math.max(12, Math.min(24, Math.floor(w / 34)));
    const cell = Math.min((w - 20) / cols, (h - 16) / rows);
    const ox = (w - cell * cols) / 2;
    const oy = (h - cell * rows) / 2;
    const r = rng(41);
    const values = [];
    for (let i = 0; i < rows * cols; i++) values.push(r());
    const cycle = 3.6;
    const f = (t % cycle) / cycle;
    for (let c = 0; c < cols; c++) {
      for (let rr = 0; rr < rows; rr++) {
        const idx = rr * cols + c;
        const x = ox + (c + 0.5) * cell;
        const y = oy + (rr + 0.5) * cell;
        // the read head sweeps column by column, with a short stagger down each column
        const order = (c + rr * 0.15) / (cols + rows * 0.15);
        const lit = Math.max(0, Math.min(1, (f * 1.25 - order) * 8));
        const fadeOut = f > 0.85 ? 1 - (f - 0.85) / 0.15 : 1;
        ctx.strokeStyle = col(p.dim, 0.35);
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.arc(x, y, cell * 0.38, 0, TAU); ctx.stroke();
        if (lit > 0) {
          const v = values[idx];
          const sp = p.spectrum[Math.min(p.spectrum.length - 1, Math.floor(v * p.spectrum.length))];
          ctx.fillStyle = col(sp, (0.25 + 0.65 * v) * lit * fadeOut);
          ctx.beginPath(); ctx.arc(x, y, cell * 0.38 * (0.6 + 0.4 * lit), 0, TAU); ctx.fill();
        }
      }
    }
    // read head
    const hx = ox + Math.min(1, f * 1.25) * cell * cols;
    if (f < 0.8) {
      ctx.fillStyle = col(p.primary, 0.12);
      ctx.fillRect(hx - cell * 0.5, oy - 4, cell, cell * rows + 8);
      ctx.fillStyle = col(p.primary, 0.9);
      ctx.fillRect(hx - 1, oy - 6, 2, cell * rows + 12);
    }
  }

  const LOADERS = {
    helices: { label: 'Helix braid', draw: helices },
    flow: { label: 'Blood flow', draw: bloodflow },
    pulse: { label: 'Pulse trace', draw: pulse },
    centrifuge: { label: 'Centrifuge', draw: centrifuge },
    mitosis: { label: 'Cell division', draw: mitosis },
    neurons: { label: 'Neurons firing', draw: neurons },
    plate: { label: 'Assay plate', draw: plate },
  };
  const DEFAULT = 'helices';
  const STORE = 'clinsearch-loader';

  function current() {
    let name = null;
    try {
      name = new URLSearchParams(location.search).get('loader') || localStorage.getItem(STORE);
    } catch (e) { /* storage blocked */ }
    return LOADERS[name] ? name : DEFAULT;
  }

  function choose(name) {
    if (!LOADERS[name]) return;
    try { localStorage.setItem(STORE, name); } catch (e) { /* storage blocked */ }
  }

  function create(canvas) {
    const ctx = canvas.getContext('2d');
    let raf = 0;
    let t0 = 0;
    let name = current();
    let pal = palette();
    let w = 0;
    let h = 0;

    function size() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function frame(now) {
      raf = 0;
      if (!w) size();
      ctx.clearRect(0, 0, w, h);
      const t = reduceMotion.matches ? 1.3 : (now - t0) / 1000;
      ctx.lineCap = 'round';
      LOADERS[name].draw(ctx, w, h, t, pal);
      if (!reduceMotion.matches && !document.hidden) raf = requestAnimationFrame(frame);
    }

    return {
      start: function () {
        name = current();
        pal = palette();
        size();
        t0 = performance.now();
        canvas.dataset.loader = name;
        if (!raf) raf = requestAnimationFrame(frame);
      },
      stop: function () {
        if (raf) cancelAnimationFrame(raf);
        raf = 0;
      },
      use: function (next) {
        choose(next);
        name = current();
        canvas.dataset.loader = name;
        pal = palette();
        if (!raf) raf = requestAnimationFrame(frame);
      },
      get name() { return name; },
    };
  }

  // Ambient: run one loader as a page decoration while it is on screen.
  // `progress()` (0..1) reveals it left to right at full strength; the rest
  // is drawn faintly, so the section fills in as the reader scrolls.
  function mount(canvas, name, progress) {
    if (!canvas || !canvas.getContext || !LOADERS[name]) return null;
    const ctx = canvas.getContext('2d');
    let raf = 0;
    let visible = false;
    let w = 0;
    let h = 0;
    let pal = palette();
    const t0 = performance.now();

    function size() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function draw(now) {
      raf = 0;
      if (!w) size();
      const t = reduceMotion.matches ? 1.3 : (now - t0) / 1000;
      const p = reduceMotion.matches ? 1 : Math.max(0, Math.min(1, progress ? progress() : 1));
      ctx.clearRect(0, 0, w, h);
      ctx.lineCap = 'round';
      ctx.save();
      ctx.globalAlpha = 0.22;
      LOADERS[name].draw(ctx, w, h, t, pal);
      ctx.restore();
      if (p > 0) {
        // soft leading edge so the filled part does not end in a hard cut
        ctx.save();
        ctx.beginPath();
        ctx.rect(0, 0, w * p, h);
        ctx.clip();
        ctx.clearRect(0, 0, w * p, h);
        LOADERS[name].draw(ctx, w, h, t, pal);
        ctx.restore();
      }
      if (visible && !reduceMotion.matches && !document.hidden) raf = requestAnimationFrame(draw);
    }

    function wake() { if (!raf) raf = requestAnimationFrame(draw); }

    window.addEventListener('resize', function () { size(); wake(); });
    document.addEventListener('visibilitychange', wake);
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        visible = entries.some(function (e) { return e.isIntersecting; });
        if (visible) wake();
      }).observe(canvas);
    } else {
      visible = true;
    }
    size();
    wake();
    return {
      refresh: function () { pal = palette(); wake(); },
      update: wake,
    };
  }

  window.ClinLoaders = {
    mount: mount,
    list: Object.keys(LOADERS).map(function (k) { return { id: k, label: LOADERS[k].label }; }),
    current: current,
    create: create,
  };
})();
