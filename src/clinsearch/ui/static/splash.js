/* ==========================================================================
   ClinSearch splash screen.
   The splash is plain HTML and CSS, so it shows on first paint. This script
   runs the chosen loader (helix braid by default) inside it, then fades it
   out once the page and its fonts have loaded. It stays at least a short
   moment so it never flickers, and never longer than a few seconds.
   ========================================================================== */
(function () {
  'use strict';

  const splash = document.getElementById('splash');
  if (!splash) return;
  if (document.documentElement.getAttribute('data-splash') === 'skip') {
    splash.remove();
    return;
  }

  const MIN_MS = 900;
  const MAX_MS = 4000;
  const FADE_MS = 500;
  const shownAt = performance.now();

  const canvas = document.getElementById('splash-canvas');
  const loader = window.ClinLoaders && canvas ? window.ClinLoaders.create(canvas) : null;
  if (loader) loader.start();

  try { sessionStorage.setItem('clinsearch-splash', '1'); } catch (e) { /* storage blocked */ }

  function pageLoaded() {
    if (document.readyState === 'complete') return Promise.resolve();
    return new Promise(function (resolve) { window.addEventListener('load', resolve, { once: true }); });
  }

  function fontsReady() {
    return document.fonts && document.fonts.ready ? document.fonts.ready.catch(function () {}) : Promise.resolve();
  }

  function wait(ms) {
    return new Promise(function (resolve) { setTimeout(resolve, ms); });
  }

  let done = false;
  function hide() {
    if (done) return;
    done = true;
    splash.classList.add('is-leaving');
    setTimeout(function () {
      if (loader) loader.stop();
      splash.remove();
    }, FADE_MS);
  }

  Promise.race([
    Promise.all([pageLoaded(), fontsReady()]).then(function () {
      return wait(Math.max(0, MIN_MS - (performance.now() - shownAt)));
    }),
    wait(MAX_MS),
  ]).then(hide, hide);
})();
