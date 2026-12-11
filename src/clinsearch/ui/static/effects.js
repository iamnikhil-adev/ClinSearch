/**
 * ClinSearch visual effects (vanilla ES6, no dependencies).
 *
 * Small ports of interaction patterns popularised by React Bits:
 *  - Helix: a 3D DNA double helix behind the hero that the pointer and scroll turn.
 *  - TiltCard: cards that lean toward the pointer in 3D.
 *  - Scroll reveal, reading progress and scroll-linked sections.
 *  - BlurText: a heading that resolves word by word on first load.
 *  - SpotlightCard: a soft light that follows the pointer inside a card.
 *  - CountUp: figures that count up to their value when they appear.
 *
 * Every effect respects prefers-reduced-motion and leaves content readable without JS.
 */
(function () {
  'use strict';

  const reduceMotion = window.matchMedia
    ? window.matchMedia('(prefers-reduced-motion: reduce)')
    : { matches: false, addEventListener: function () {} };

  function readColor(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  }

  function hexToRgb(hex) {
    const clean = hex.replace('#', '');
    const full = clean.length === 3 ? clean.split('').map(function (c) { return c + c; }).join('') : clean;
    const num = parseInt(full, 16);
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }

  function rgba(c, a) {
    return 'rgba(' + c[0] + ',' + c[1] + ',' + c[2] + ',' + a.toFixed(3) + ')';
  }

  // ---------------------------------------------------------------------------
  // Helix: a DNA double helix drawn in 3D (perspective-projected canvas 2D).
  // It turns slowly on its own, the pointer tilts it, and page scroll spins it
  // (one full turn per SCROLL_PER_TURN pixels, eased so it glides to a stop).
  // ---------------------------------------------------------------------------
  function initHelix(canvas) {
    if (!canvas || !canvas.getContext) return null;
    const ctx = canvas.getContext('2d');
    const pointer = { x: 0, y: 0, tx: 0, ty: 0 };
    let width = 0;
    let height = 0;
    let raf = 0;
    let visible = true;
    const SCROLL_PER_TURN = 520;
    let scrollTurn = 0;
    let scrollTarget = 0;
    let start = performance.now();
    let colors = { a: [10, 107, 91], b: [226, 185, 0], spectrum: null };
    let weight = 1;
    let strength = 1;

    function refreshColors() {
      const spectrum = readColor('--helix-spectrum', '');
      colors = {
        a: hexToRgb(readColor('--helix-a', '#0a6b5b')),
        b: hexToRgb(readColor('--helix-b', '#e2b900')),
        spectrum: spectrum ? spectrum.split(/[\s,]+/).filter(Boolean).map(hexToRgb) : null,
      };
      // Light backgrounds need heavier, stronger strands to read as clearly as on dark.
      weight = parseFloat(readColor('--helix-weight', '1')) || 1;
      strength = parseFloat(readColor('--helix-strength', '1')) || 1;
    }

    function spectrumAt(u) {
      const list = colors.spectrum;
      const pos = Math.min(0.999, Math.max(0, u)) * (list.length - 1);
      const i = Math.floor(pos);
      const f = pos - i;
      const c0 = list[i];
      const c1 = list[Math.min(list.length - 1, i + 1)];
      return [0, 1, 2].map(function (k) { return Math.round(c0[k] + (c1[k] - c0[k]) * f); });
    }

    function resize() {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function project(x, y, z, tiltX, tiltY, cx, cy, focal) {
      // Rotate around the x axis (pointer y), then the y axis (pointer x).
      let y1 = y * Math.cos(tiltX) - z * Math.sin(tiltX);
      let z1 = y * Math.sin(tiltX) + z * Math.cos(tiltX);
      let x2 = x * Math.cos(tiltY) + z1 * Math.sin(tiltY);
      let z2 = -x * Math.sin(tiltY) + z1 * Math.cos(tiltY);
      const scale = focal / (focal + z2);
      return { x: cx + x2 * scale, y: cy + y1 * scale, z: z2, s: scale };
    }

    let fadeGradient = null;
    let fadeWidth = 0;
    function edgeFade() {
      if (!fadeGradient || fadeWidth !== width) {
        fadeGradient = ctx.createLinearGradient(0, 0, width, 0);
        fadeGradient.addColorStop(0, 'rgba(0,0,0,0)');
        fadeGradient.addColorStop(0.12, '#000');
        fadeGradient.addColorStop(0.88, '#000');
        fadeGradient.addColorStop(1, 'rgba(0,0,0,0)');
        fadeWidth = width;
      }
      return fadeGradient;
    }

    function draw(now) {
      const t = (now - start) / 1000;
      const intro = Math.min(1, t / 1.8);
      const introEase = 1 - Math.pow(1 - intro, 3);
      pointer.x += (pointer.tx - pointer.x) * 0.06;
      pointer.y += (pointer.ty - pointer.y) * 0.06;

      ctx.clearRect(0, 0, width, height);
      const narrow = width < 700;
      const radius = narrow ? 30 : 44;
      const length = width * 1.08;
      const turns = narrow ? 2.6 : Math.max(3, width / 260);
      const steps = narrow ? 150 : 260;
      const cx = width / 2;
      const cy = narrow ? 64 : height - 78;
      const focal = 900;
      const tiltX = 0.28 + pointer.y * 0.5;
      const tiltY = pointer.x * 0.22;
      if (!reduceMotion.matches) scrollTurn += (scrollTarget - scrollTurn) * 0.12;
      const phase = t * 0.5 + scrollTurn;
      const fadeScale = narrow ? 0.85 : 1;

      const strandA = [];
      const strandB = [];
      for (let i = 0; i <= steps; i++) {
        const u = i / steps;
        const x = (u - 0.5) * length;
        const theta = u * turns * Math.PI * 2 + phase;
        strandA.push(project(x, Math.cos(theta) * radius, Math.sin(theta) * radius, tiltX, tiltY, cx, cy, focal));
        strandB.push(project(x, Math.cos(theta + Math.PI) * radius, Math.sin(theta + Math.PI) * radius, tiltX, tiltY, cx, cy, focal));
      }
      const visibleSteps = Math.floor(steps * introEase);
      const items = [];
      for (let i = 0; i < visibleSteps; i++) {
        const u = i / steps;
        const edge = Math.pow(Math.sin(Math.PI * u), 0.6);
        items.push({ kind: 'seg', a: strandA[i], b: strandA[i + 1], edge: edge, z: (strandA[i].z + strandA[i + 1].z) / 2 });
        items.push({ kind: 'seg', a: strandB[i], b: strandB[i + 1], edge: edge, z: (strandB[i].z + strandB[i + 1].z) / 2 });
        if (i % 6 === 0) items.push({ kind: 'rung', a: strandA[i], b: strandB[i], edge: edge, u: u, z: (strandA[i].z + strandB[i].z) / 2 });
      }
      items.sort(function (m, n) { return n.z - m.z; });

      items.forEach(function (it) {
        const depth = Math.max(0.1, Math.min(1, 0.55 - it.z / (radius * 2.4)));
        if (it.kind === 'seg') {
          ctx.lineCap = 'round';
          ctx.lineWidth = (narrow ? 2.2 : 3.2) * weight * it.a.s * (0.55 + depth * 0.6);
          ctx.strokeStyle = rgba(colors.a, Math.min(1, (0.12 + 0.62 * depth) * it.edge * fadeScale * strength));
          ctx.beginPath(); ctx.moveTo(it.a.x, it.a.y); ctx.lineTo(it.b.x, it.b.y); ctx.stroke();
          return;
        }
        const alpha = Math.min(1, (0.1 + 0.5 * depth) * it.edge * fadeScale * strength);
        const mx = (it.a.x + it.b.x) / 2;
        const my = (it.a.y + it.b.y) / 2;
        ctx.lineCap = 'round';
        ctx.lineWidth = (narrow ? 1.6 : 2.2) * weight * (it.a.s + it.b.s) / 2;
        const rungB = colors.spectrum ? spectrumAt(it.u) : colors.b;
        ctx.strokeStyle = rgba(colors.spectrum ? rungB : colors.a, alpha);
        ctx.beginPath(); ctx.moveTo(it.a.x, it.a.y); ctx.lineTo(mx, my); ctx.stroke();
        ctx.strokeStyle = rgba(rungB, Math.min(1, alpha * 1.5));
        ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(it.b.x, it.b.y); ctx.stroke();
      });

      // Fade both ends of the helix inside the canvas. A CSS mask here forced a repaint on every scroll frame.
      ctx.globalCompositeOperation = 'destination-in';
      ctx.fillStyle = edgeFade();
      ctx.fillRect(0, 0, width, height);
      ctx.globalCompositeOperation = 'source-over';
    }

    function loop(now) {
      raf = 0;
      draw(now);
      if (!reduceMotion.matches && visible && !document.hidden) raf = requestAnimationFrame(loop);
    }

    function wake() {
      if (!raf) raf = requestAnimationFrame(loop);
    }

    function renderStill() {
      start = performance.now() - 4000;
      draw(performance.now());
    }

    resize();
    refreshColors();
    if (reduceMotion.matches) renderStill();
    else wake();

    const hero = canvas.parentElement;
    hero.addEventListener('pointermove', function (e) {
      const rect = hero.getBoundingClientRect();
      pointer.tx = (e.clientX - rect.left) / rect.width - 0.5;
      pointer.ty = (e.clientY - rect.top) / rect.height - 0.5;
    });
    hero.addEventListener('pointerleave', function () {
      pointer.tx = 0;
      pointer.ty = 0;
    });
    window.addEventListener('resize', function () {
      resize();
      if (reduceMotion.matches) renderStill();
    });
    document.addEventListener('visibilitychange', function () {
      if (!document.hidden && !reduceMotion.matches) wake();
    });
    if ('IntersectionObserver' in window) {
      new IntersectionObserver(function (entries) {
        visible = entries.some(function (entry) { return entry.isIntersecting; });
        if (visible && !reduceMotion.matches) wake();
      }).observe(canvas);
    }
    if (reduceMotion.addEventListener) {
      reduceMotion.addEventListener('change', function () {
        if (reduceMotion.matches) renderStill();
        else wake();
      });
    }

    return {
      refresh: function () {
        refreshColors();
        if (reduceMotion.matches) renderStill();
        else wake();
      },
      // The horizontal band (in CSS px, relative to the canvas) the helix is drawn in.
      band: function () {
        const narrow = width < 700;
        const cy = narrow ? 64 : height - 78;
        const half = narrow ? 64 : 90;
        return { top: Math.max(0, cy - half), height: Math.min(height, half * 2) };
      },
      // Takes the page's scroll offset in pixels. Reduced motion keeps the still frame.
      setScroll: function (scrollY) {
        scrollTarget = (scrollY / SCROLL_PER_TURN) * Math.PI * 2;
        if (!reduceMotion.matches && visible) wake();
      },
    };
  }

  // ---------------------------------------------------------------------------
  // BlurText: split a heading into words and let them resolve in sequence.
  // ---------------------------------------------------------------------------
  function initBlurText(el) {
    if (!el || reduceMotion.matches) return;
    const text = el.textContent.trim();
    el.setAttribute('aria-label', text);
    el.textContent = '';
    text.split(/(\s+)/).forEach(function (part, idx) {
      if (/^\s+$/.test(part)) {
        el.appendChild(document.createTextNode(' '));
        return;
      }
      const span = document.createElement('span');
      span.className = 'blur-word';
      span.setAttribute('aria-hidden', 'true');
      span.style.setProperty('--i', String(Math.floor(idx / 2)));
      span.textContent = part;
      el.appendChild(span);
    });
    el.classList.add('blur-ready');
  }

  // ---------------------------------------------------------------------------
  // SpotlightCard: one delegated listener drives every card in a container.
  // ---------------------------------------------------------------------------
  function initSpotlight(container, selector) {
    if (!container) return;
    container.addEventListener('pointermove', function (e) {
      const card = e.target.closest(selector);
      if (!card) return;
      const rect = card.getBoundingClientRect();
      card.style.setProperty('--mx', (e.clientX - rect.left) + 'px');
      card.style.setProperty('--my', (e.clientY - rect.top) + 'px');
    });
  }

  // ---------------------------------------------------------------------------
  // CountUp: animate a number into an element, keeping any suffix.
  // ---------------------------------------------------------------------------
  function countUp(el, value, options) {
    if (!el) return;
    const opts = options || {};
    const suffix = opts.suffix || '';
    const duration = opts.duration || 900;
    const decimals = opts.decimals || 0;
    const format = function (n) {
      return n.toLocaleString(undefined, {
        minimumFractionDigits: decimals,
        maximumFractionDigits: decimals,
      }) + suffix;
    };
    if (!isFinite(value) || reduceMotion.matches) {
      el.textContent = isFinite(value) ? format(value) : String(value);
      return;
    }
    const begin = performance.now();
    function frame(now) {
      const p = Math.min(1, (now - begin) / duration);
      const eased = 1 - Math.pow(1 - p, 4);
      el.textContent = format(value * eased);
      if (p < 1) requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
  }

  // ---------------------------------------------------------------------------
  // TiltCard: cards lean a few degrees toward the pointer (3D perspective).
  // ---------------------------------------------------------------------------
  function initTilt(container, selector, maxDeg) {
    if (!container || !window.matchMedia('(hover: hover) and (pointer: fine)').matches) return;
    const limit = maxDeg || 4;
    container.addEventListener('pointermove', function (e) {
      if (reduceMotion.matches) return;
      const card = e.target.closest(selector);
      if (!card) return;
      const rect = card.getBoundingClientRect();
      const px = (e.clientX - rect.left) / rect.width - 0.5;
      const py = (e.clientY - rect.top) / rect.height - 0.5;
      card.style.setProperty('--ry', (px * limit * 2).toFixed(2) + 'deg');
      card.style.setProperty('--rx', (-py * limit * 2).toFixed(2) + 'deg');
    });
    container.addEventListener('pointerout', function (e) {
      const card = e.target.closest(selector);
      if (card && !card.contains(e.relatedTarget)) {
        card.style.setProperty('--rx', '0deg');
        card.style.setProperty('--ry', '0deg');
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Scroll: reveal-on-scroll, top bar state, reading progress, hero parallax,
  // and a progress value for scroll-linked sections. One rAF-throttled handler.
  // ---------------------------------------------------------------------------
  function initScroll(options) {
    const root = document.documentElement;
    const topbar = options.topbar;
    const hero = options.hero;
    const helix = options.helix;
    const linked = Array.prototype.slice.call(document.querySelectorAll('[data-scroll-progress]'));
    let ticking = false;

    function update() {
      ticking = false;
      const y = window.scrollY;
      const max = Math.max(1, root.scrollHeight - window.innerHeight);
      if (topbar) topbar.classList.toggle('is-scrolled', y > 8);
      root.style.setProperty('--page-progress', (y / max).toFixed(4));
      if (hero) {
        const h = hero.offsetHeight || 1;
        const p = Math.min(1, Math.max(0, y / h));
        root.style.setProperty('--hero-progress', p.toFixed(4));
        if (helix) helix.setScroll(y);
      }
      linked.forEach(function (el) {
        const rect = el.getBoundingClientRect();
        const span = rect.height + window.innerHeight * 0.4;
        const p = Math.min(1, Math.max(0, (window.innerHeight * 0.85 - rect.top) / span));
        el.style.setProperty('--progress', p.toFixed(4));
      });
    }

    function onScroll() {
      if (!ticking) {
        ticking = true;
        requestAnimationFrame(update);
      }
    }

    window.addEventListener('scroll', onScroll, { passive: true });
    window.addEventListener('resize', onScroll);
    update();
    return { update: update };
  }

  // Elements start visible; JS opts them into the reveal only when it can run it.
  function observeReveal(elements) {
    if (!('IntersectionObserver' in window) || reduceMotion.matches) return;
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          const el = entry.target;
          el.classList.add('is-visible');
          io.unobserve(el);
          // Hand the element back to its normal styles once the entrance is over.
          setTimeout(function () { el.classList.remove('reveal', 'is-visible'); }, 1600);
        }
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.12 });
    Array.prototype.forEach.call(elements, function (el) {
      if (el.classList.contains('is-visible')) return;
      el.classList.add('reveal');
      io.observe(el);
    });
  }

  // ---------------------------------------------------------------------------
  // Handoff: a snapshot of part of a canvas flies to another element and
  // dissolves, so one animation appears to travel into another place.
  // The ghost is positioned in page coordinates so scrolling during the
  // flight does not throw it off.
  // ---------------------------------------------------------------------------
  function snapshot(canvas, crop) {
    const rect = canvas.getBoundingClientRect();
    const sx = canvas.width / Math.max(1, rect.width);
    const sy = canvas.height / Math.max(1, rect.height);
    const top = crop ? crop.top : 0;
    const height = crop ? crop.height : rect.height;
    const ghost = document.createElement('canvas');
    ghost.className = 'handoff-ghost';
    ghost.width = Math.max(1, Math.round(rect.width * sx));
    ghost.height = Math.max(1, Math.round(height * sy));
    ghost.getContext('2d').drawImage(canvas, 0, top * sy, ghost.width, ghost.height, 0, 0, ghost.width, ghost.height);
    ghost.style.left = rect.left + window.scrollX + 'px';
    ghost.style.top = rect.top + top + window.scrollY + 'px';
    ghost.style.width = rect.width + 'px';
    ghost.style.height = height + 'px';
    return ghost;
  }

  function flyTo(canvas, crop, target, duration) {
    if (reduceMotion.matches || !canvas || !target || !canvas.animate) return null;
    const ghost = snapshot(canvas, crop);
    document.body.appendChild(ghost);
    const from = ghost.getBoundingClientRect();
    const to = target.getBoundingClientRect();
    const dx = to.left - from.left;
    const dy = to.top - from.top;
    const scaleX = to.width / Math.max(1, from.width);
    const scaleY = to.height / Math.max(1, from.height);
    const anim = ghost.animate([
      { transform: 'translate(0, 0) scale(1, 1)', opacity: 1 },
      { transform: 'translate(' + dx * 0.55 + 'px, ' + (dy * 0.45 - 24) + 'px) scale(' + (1 + (scaleX - 1) * 0.6) + ', ' + (1 + (scaleY - 1) * 0.6) + ')', opacity: 1, offset: 0.55 },
      { transform: 'translate(' + dx + 'px, ' + dy + 'px) scale(' + scaleX + ', ' + scaleY + ')', opacity: 0 },
    ], { duration: duration || 900, easing: 'cubic-bezier(0.22, 1, 0.36, 1)', fill: 'forwards' });
    anim.finished.then(function () { ghost.remove(); }, function () { ghost.remove(); });
    return anim;
  }

  function dissolve(canvas, duration) {
    if (reduceMotion.matches || !canvas || !canvas.animate || !canvas.offsetWidth) return null;
    const ghost = snapshot(canvas, null);
    document.body.appendChild(ghost);
    const anim = ghost.animate([
      { opacity: 1, transform: 'scale(1)', filter: 'blur(0px)' },
      { opacity: 0, transform: 'scale(0.96)', filter: 'blur(6px)' },
    ], { duration: duration || 450, easing: 'ease-out', fill: 'forwards' });
    anim.finished.then(function () { ghost.remove(); }, function () { ghost.remove(); });
    return anim;
  }

  window.ClinEffects = {
    flyTo: flyTo,
    dissolve: dissolve,
    initHelix: initHelix,
    initTilt: initTilt,
    initScroll: initScroll,
    observeReveal: observeReveal,
    initBlurText: initBlurText,
    initSpotlight: initSpotlight,
    countUp: countUp,
    prefersReducedMotion: function () { return reduceMotion.matches; },
  };
})();
