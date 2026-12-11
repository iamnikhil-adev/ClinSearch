/**
 * ClinSearch visual effects (vanilla ES6, no dependencies).
 *
 * Small ports of interaction patterns popularised by React Bits:
 *  - Threads: a field of flowing lines behind the hero that bends around the pointer.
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

  // ---------------------------------------------------------------------------
  // Value noise (deterministic, cheap) used to drive the thread field.
  // ---------------------------------------------------------------------------
  function hash(n) {
    const s = Math.sin(n * 127.1) * 43758.5453123;
    return s - Math.floor(s);
  }

  function noise2(x, y) {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const xf = x - xi;
    const yf = y - yi;
    const u = xf * xf * (3 - 2 * xf);
    const v = yf * yf * (3 - 2 * yf);
    const a = hash(xi + yi * 57);
    const b = hash(xi + 1 + yi * 57);
    const c = hash(xi + (yi + 1) * 57);
    const d = hash(xi + 1 + (yi + 1) * 57);
    return (a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v) * 2 - 1;
  }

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

  // ---------------------------------------------------------------------------
  // Threads
  // ---------------------------------------------------------------------------
  function initThreads(canvas) {
    if (!canvas || !canvas.getContext) return null;
    const ctx = canvas.getContext('2d');
    const LINE_COUNT = 26;
    const pointer = { x: -9999, y: -9999, tx: -9999, ty: -9999, strength: 0, target: 0 };
    let width = 0;
    let height = 0;
    let dpr = 1;
    let raf = 0;
    let visible = true;
    let start = performance.now();
    let colors = { a: [58, 46, 140], b: [217, 70, 122] };

    function refreshColors() {
      colors = {
        a: hexToRgb(readColor('--thread-a', '#3a2e8c')),
        b: hexToRgb(readColor('--thread-b', '#d9467a')),
      };
    }

    function resize() {
      const rect = canvas.getBoundingClientRect();
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = rect.width;
      height = rect.height;
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function draw(now) {
      const t = (now - start) / 1000;
      const intro = Math.min(1, t / 1.6);
      const introEase = 1 - Math.pow(1 - intro, 3);

      pointer.x += (pointer.tx - pointer.x) * 0.12;
      pointer.y += (pointer.ty - pointer.y) * 0.12;
      pointer.strength += (pointer.target - pointer.strength) * 0.06;

      ctx.clearRect(0, 0, width, height);
      ctx.lineWidth = 1.1;
      const top = height * 0.12;
      const band = height * 0.62;
      const step = Math.max(6, width / 160);

      for (let i = 0; i < LINE_COUNT; i++) {
        const p = i / (LINE_COUNT - 1);
        const baseY = top + band * p;
        const mix = p;
        const r = Math.round(colors.a[0] + (colors.b[0] - colors.a[0]) * mix);
        const g = Math.round(colors.a[1] + (colors.b[1] - colors.a[1]) * mix);
        const b = Math.round(colors.a[2] + (colors.b[2] - colors.a[2]) * mix);
        const alpha = (0.07 + 0.16 * Math.sin(Math.PI * p)) * introEase;
        ctx.strokeStyle = 'rgba(' + r + ',' + g + ',' + b + ',' + alpha.toFixed(3) + ')';
        ctx.beginPath();
        const reveal = width * introEase;
        for (let x = 0; x <= reveal + step; x += step) {
          const nx = x / width;
          const amp = 26 + 34 * Math.sin(Math.PI * nx);
          let y = baseY
            + noise2(nx * 2.4 + t * 0.12, i * 0.21 + t * 0.05) * amp
            + Math.sin(nx * 6.2 + t * 0.6 + i * 0.35) * 5;
          const dx = x - pointer.x;
          const dy = y - pointer.y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          const radius = 150;
          if (dist < radius && pointer.strength > 0.01) {
            const push = (1 - dist / radius);
            y += (dy >= 0 ? 1 : -1) * push * push * 42 * pointer.strength;
          }
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    function loop(now) {
      raf = 0;
      draw(now);
      if (!reduceMotion.matches && visible && !document.hidden) {
        raf = requestAnimationFrame(loop);
      }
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
    if (reduceMotion.matches) {
      renderStill();
    } else {
      wake();
    }

    const hero = canvas.parentElement;
    hero.addEventListener('pointermove', function (e) {
      const rect = canvas.getBoundingClientRect();
      pointer.tx = e.clientX - rect.left;
      pointer.ty = e.clientY - rect.top;
      if (pointer.x < -1000) {
        pointer.x = pointer.tx;
        pointer.y = pointer.ty;
      }
      pointer.target = 1;
    });
    hero.addEventListener('pointerleave', function () {
      pointer.target = 0;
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

  window.ClinEffects = {
    initThreads: initThreads,
    initBlurText: initBlurText,
    initSpotlight: initSpotlight,
    countUp: countUp,
    prefersReducedMotion: function () { return reduceMotion.matches; },
  };
})();
