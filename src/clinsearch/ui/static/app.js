/**
 * ClinSearch Interactive Literature Dashboard - Vanilla ES6 Client
 */

document.addEventListener('DOMContentLoaded', () => {
  const effects = window.ClinEffects || null;

  // DOM Elements
  const queryInput = document.getElementById('query-input');
  const topKGroup = document.getElementById('top-k-select');
  const modeGroup = document.getElementById('mode-select');
  const btnSearch = document.getElementById('btn-search');
  const btnAsk = document.getElementById('btn-ask');
  const btnCopyAnswer = document.getElementById('btn-copy-answer');
  const btnTheme = document.getElementById('btn-theme');
  const askShortcut = document.getElementById('ask-shortcut');
  const toast = document.getElementById('toast');

  // Status
  const statusRoot = document.getElementById('runtime-badges');
  const healthBadge = document.getElementById('badge-health');
  const healthText = document.getElementById('health-text');
  const statusPanel = document.getElementById('status-panel');
  const indexText = document.getElementById('index-text');
  const chunksText = document.getElementById('chunks-text');
  const deviceText = document.getElementById('device-text');
  const modeText = document.getElementById('mode-text');
  const versionText = document.getElementById('version-text');

  // Feedback & Sections
  const loadingSpinner = document.getElementById('loading-spinner');
  const spinnerMsg = document.getElementById('spinner-msg');
  const errorBanner = document.getElementById('error-banner');
  const errorTitle = document.getElementById('error-title');
  const errorDetail = document.getElementById('error-detail');

  // Results Elements
  const resultsWorkspace = document.getElementById('results-workspace');
  const abstainCard = document.getElementById('abstain-card');
  const abstainReason = document.getElementById('abstain-reason');
  const answerCard = document.getElementById('answer-card');
  const answerContent = document.getElementById('answer-content');
  const claimsTableBody = document.getElementById('claims-table-body');
  const evidenceCount = document.getElementById('evidence-count');
  const evidenceContainer = document.getElementById('evidence-cards-container');

  // Provenance Elements
  const statLatency = document.getElementById('stat-latency');
  const statCandidates = document.getElementById('stat-candidates');
  const statIndexId = document.getElementById('stat-index-id');
  const statEngine = document.getElementById('stat-engine');

  let activeIndexId = '';

  // 0. Visual effects
  let helix = null;
  let scroller = null;
  if (effects) {
    effects.initBlurText(document.querySelector('[data-blur-text]'));
    helix = effects.initHelix(document.getElementById('helix-canvas'));
    effects.initSpotlight(evidenceContainer, '.evidence-card');
    effects.initTilt(evidenceContainer, '.evidence-card', 3);
    effects.initTilt(document.querySelector('.how-steps'), '.how-step', 5);
    scroller = effects.initScroll({
      topbar: document.getElementById('topbar'),
      hero: document.querySelector('.hero'),
      helix: helix,
    });
    effects.observeReveal(document.querySelectorAll('.how-step, .how-title, .how-lede'));
  }

  // The "How an answer is built" track is drawn as a blood vessel that fills
  // with flowing cells as the section scrolls into view.
  let vessel = null;
  const howSection = document.getElementById('how-it-works');
  const vesselCanvas = document.getElementById('how-vessel');
  if (window.ClinLoaders && howSection && vesselCanvas) {
    vesselCanvas.parentElement.classList.add('has-vessel');
    vessel = window.ClinLoaders.mount(vesselCanvas, 'flow', function () {
      return parseFloat(howSection.style.getPropertyValue('--progress')) || 0;
    });
  }

  // Theme toggle (the initial theme is applied inline in index.html before paint)
  function syncThemeButton() {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    btnTheme.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  }
  syncThemeButton();
  btnTheme.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try {
      localStorage.setItem('clinsearch-theme', next);
    } catch (e) {
      console.warn('Could not save theme preference:', e);
    }
    syncThemeButton();
    if (helix) helix.refresh();
    if (vessel) vessel.refresh();
  });

  // Keyboard shortcut label matches the platform
  if (/Mac|iPhone|iPad/.test(navigator.platform || '')) {
    askShortcut.textContent = '⌘ ↵';
  }

  // 1. Initial Health and Stats Load
  async function fetchAppStatus() {
    try {
      const [healthRes, statsRes] = await Promise.all([
        fetch('/health'),
        fetch('/api/v1/stats'),
      ]);

      if (healthRes.ok) {
        const health = await healthRes.json();
        const ready = health.status === 'healthy';
        healthText.textContent = ready ? 'Ready' : health.status;
        statusRoot.dataset.state = ready ? 'ready' : 'degraded';
        activeIndexId = health.index_id || 'unknown';
        indexText.textContent = activeIndexId;
        deviceText.textContent = (health.device || 'cpu').toUpperCase();
        if (health.version) versionText.textContent = health.version;
      } else {
        healthText.textContent = 'Unavailable';
        statusRoot.dataset.state = 'offline';
      }

      if (statsRes.ok) {
        const stats = await statsRes.json();
        modeText.textContent = stats.generation_mode === 'mock' ? 'Fast (extractive)' : 'Real (language model)';
        if (typeof stats.total_chunks === 'number') {
          chunksText.textContent = stats.total_chunks.toLocaleString();
        }
        if (stats.version) versionText.textContent = stats.version;
        setRadio(modeGroup, stats.generation_mode || 'real');
      }
    } catch (err) {
      healthText.textContent = 'Offline';
      statusRoot.dataset.state = 'offline';
      console.warn('Could not fetch application status:', err);
    }
  }

  fetchAppStatus();

  // Status popover
  function setStatusOpen(open) {
    statusPanel.hidden = !open;
    healthBadge.setAttribute('aria-expanded', String(open));
  }
  healthBadge.addEventListener('click', e => {
    e.stopPropagation();
    setStatusOpen(statusPanel.hidden);
  });
  document.addEventListener('click', e => {
    if (!statusPanel.hidden && !statusRoot.contains(e.target)) setStatusOpen(false);
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !statusPanel.hidden) {
      setStatusOpen(false);
      healthBadge.focus();
    }
  });

  // Radio-group helpers for the segmented controls
  function getRadio(group, fallback) {
    const checked = group.querySelector('input:checked');
    return checked ? checked.value : fallback;
  }

  function setRadio(group, value) {
    const input = group.querySelector(`input[value="${value}"]`);
    if (input) input.checked = true;
  }

  // 2. Example Query Chips
  document.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', () => {
      queryInput.value = chip.getAttribute('data-query') || '';
      queryInput.focus();
    });
  });

  // Keyboard: Ctrl/Cmd+Enter asks, "/" focuses the question box
  queryInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      if (!btnAsk.disabled) handleAsk();
    }
  });
  document.addEventListener('keydown', e => {
    const tag = (e.target && e.target.tagName) || '';
    if (e.key === '/' && !/INPUT|TEXTAREA|SELECT/.test(tag) && !e.metaKey && !e.ctrlKey) {
      e.preventDefault();
      queryInput.focus();
    }
  });

  // 3. UI State Helpers
  // Loading animation: one canvas, several switchable styles (see loaders.js).
  const loaderCanvas = document.getElementById('loader-canvas');
  const loaderPicker = document.getElementById('loader-picker');
  const loader = window.ClinLoaders && loaderCanvas ? window.ClinLoaders.create(loaderCanvas) : null;

  function renderLoaderPicker() {
    if (!loader || !loaderPicker) return;
    loaderPicker.replaceChildren();
    window.ClinLoaders.list.forEach(function (item) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.setAttribute('role', 'radio');
      btn.dataset.loader = item.id;
      btn.textContent = item.label;
      btn.setAttribute('aria-checked', String(item.id === loader.name));
      btn.addEventListener('click', function () {
        loader.use(item.id);
        loaderPicker.querySelectorAll('button').forEach(function (b) {
          b.setAttribute('aria-checked', String(b.dataset.loader === loader.name));
        });
      });
      loaderPicker.appendChild(btn);
    });
  }

  // Handoff: the hero helix flies into the loading panel while an answer is
  // built, and comes back once the loader dissolves.
  const heroHelix = document.getElementById('helix-canvas');
  const loaderStage = loaderCanvas ? loaderCanvas.closest('.loader-stage') : null;

  function dockHeroHelix() {
    if (!effects || !helix || !heroHelix || !loaderStage || heroHelix.classList.contains('is-docked')) return;
    loaderStage.classList.remove('is-arriving');
    void loaderStage.offsetWidth; // restart the arrival animation
    if (effects.flyTo(heroHelix, helix.band(), loaderCanvas, 900)) loaderStage.classList.add('is-arriving');
    heroHelix.classList.add('is-docked');
  }

  function undockHeroHelix() {
    if (!heroHelix || !heroHelix.classList.contains('is-docked')) return;
    heroHelix.classList.remove('is-docked');
    if (heroHelix.animate && !(effects && effects.prefersReducedMotion())) {
      heroHelix.animate([{ opacity: 0 }, {}], { duration: 700, delay: 150, easing: 'ease-out', fill: 'backwards' });
    }
  }

  function endLoading() {
    if (!loadingSpinner.classList.contains('hidden') && effects && loaderCanvas) {
      effects.dissolve(loaderCanvas, 450);
    }
    loadingSpinner.classList.add('hidden');
    if (loader) loader.stop();
    undockHeroHelix();
  }

  function setBusy(isBusy, message = 'Processing...', kind = 'ask') {
    if (isBusy) {
      spinnerMsg.textContent = message;
      loadingSpinner.dataset.kind = kind;
      loadingSpinner.classList.remove('hidden');
      if (loader) {
        loader.start();
        renderLoaderPicker();
      }
      dockHeroHelix();
      errorBanner.classList.add('hidden');
      btnSearch.disabled = true;
      btnAsk.disabled = true;
      loadingSpinner.scrollIntoView({ behavior: smoothBehavior(), block: 'nearest' });
    } else {
      endLoading();
      btnSearch.disabled = false;
      btnAsk.disabled = false;
    }
  }

  function smoothBehavior() {
    return effects && effects.prefersReducedMotion() ? 'auto' : 'smooth';
  }

  async function readBody(res) {
    try {
      return await res.json();
    } catch (e) {
      return { detail: 'The server returned an unexpected response (HTTP ' + res.status + '). Please try again in a moment.' };
    }
  }

  function formatDetail(detail) {
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
      return detail.map(function (d) {
        var field = d && d.loc ? d.loc.filter(function (x) { return x !== 'body'; }).join('.') : '';
        return (field ? field + ': ' : '') + ((d && d.msg) || JSON.stringify(d));
      }).join('; ');
    }
    return JSON.stringify(detail);
  }

  function humanizeTitle(title) {
    // "ModelLoadError" -> "Model load error"; plain titles pass through unchanged
    if (!/^[A-Z][a-zA-Z]+$/.test(title) || !/[a-z][A-Z]/.test(title)) return title;
    const words = title.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase();
    return words.charAt(0).toUpperCase() + words.slice(1);
  }

  function showError(title, detail) {
    errorTitle.textContent = humanizeTitle(String(title));
    errorDetail.textContent = formatDetail(detail);
    errorBanner.classList.remove('hidden');
    resultsWorkspace.classList.add('hidden');
  }

  function clearResults() {
    errorBanner.classList.add('hidden');
    resultsWorkspace.classList.add('hidden');
    abstainCard.classList.add('hidden');
    answerCard.classList.add('hidden');
    evidenceContainer.innerHTML = '';
    claimsTableBody.innerHTML = '';
  }

  function showToast(message) {
    toast.textContent = message;
    toast.hidden = false;
    clearTimeout(showToast.timer);
    showToast.timer = setTimeout(() => {
      toast.hidden = true;
    }, 1800);
  }

  // 4. Citation Click to Scroll & Highlight
  function scrollToEvidence(citationId) {
    // citationId is format "E1", "E2"
    const cardId = `evidence-${citationId}`;
    const targetCard = document.getElementById(cardId);
    if (targetCard) {
      // A card still waiting for its scroll reveal shows at once when cited.
      targetCard.classList.remove('reveal', 'is-visible');
      targetCard.scrollIntoView({ behavior: smoothBehavior(), block: 'nearest' });
      targetCard.classList.remove('pulse-highlight');
      // Restart the ring animation when the same citation is selected twice.
      void targetCard.offsetWidth;
      targetCard.classList.add('pulse-highlight');
      setTimeout(() => {
        targetCard.classList.remove('pulse-highlight');
      }, 1900);
    }
  }

  // Link a citation and its passage while either is hovered or focused
  function setLinked(citationId, on) {
    if (!citationId) return;
    const card = document.getElementById(`evidence-${citationId}`);
    if (card) card.classList.toggle('is-linked', on);
    document.querySelectorAll(`.citation-badge[data-citation="${citationId}"]`).forEach(b => {
      b.classList.toggle('is-linked', on);
    });
  }

  function linkedIdFrom(target) {
    const badge = target.closest && target.closest('.citation-badge');
    if (badge) return badge.getAttribute('data-citation');
    const card = target.closest && target.closest('.evidence-card');
    return card ? card.dataset.citation : null;
  }

  ['pointerover', 'focusin'].forEach(type => {
    document.addEventListener(type, e => setLinked(linkedIdFrom(e.target), true));
  });
  ['pointerout', 'focusout'].forEach(type => {
    document.addEventListener(type, e => setLinked(linkedIdFrom(e.target), false));
  });

  // 5. Render Citations as Interactive Badges
  function renderAnswerTextWithCitations(rawText) {
    if (!rawText) return '';
    // Escape model output first, then turn citation markers like [E1] or E1 into badges
    return escapeHtml(rawText).replace(/\[?\b(E\d+)\b\]?/g, (match, citationId) => {
      return `<button type="button" class="citation-badge" data-citation="${citationId}" aria-label="Show source ${citationId}">${citationId}</button>`;
    });
  }

  // Sentences resolve in sequence, so the answer reads as it appears
  function renderAnswer(rawText) {
    const sentences = String(rawText).split(/(?<=[.!?](?:\s*\[?E\d+\]?)*)\s+/);
    return sentences
      .map((sentence, i) => `<span class="answer-sentence" style="--i:${i}">${renderAnswerTextWithCitations(sentence)}</span>`)
      .join(' ');
  }

  // Delegate citation badge click
  document.addEventListener('click', e => {
    const btn = e.target.closest('.citation-badge');
    if (btn) {
      const citationId = btn.getAttribute('data-citation');
      if (citationId) {
        scrollToEvidence(citationId);
      }
    }
  });

  // 6. Copy Answer to Clipboard
  if (btnCopyAnswer) {
    btnCopyAnswer.addEventListener('click', () => {
      const text = answerContent.textContent || '';
      if (!navigator.clipboard) {
        showToast('Copying is not available in this browser');
        return;
      }
      navigator.clipboard.writeText(text).then(
        () => showToast('Answer copied'),
        () => showToast('Could not copy the answer'),
      );
    });
  }

  // 7. Search Handler (POST /api/v1/search)
  async function handleSearch() {
    const query = queryInput.value.trim();
    if (!query) {
      showError('Add a question first', 'Type a biomedical question or pick an example, then search again.');
      queryInput.focus();
      return;
    }

    const topK = parseInt(getRadio(topKGroup, '5'), 10) || 5;
    clearResults();
    setBusy(true, 'Searching the index and reranking passages', 'search');

    const startTime = performance.now();
    try {
      const res = await fetch('/api/v1/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: query, top_k: topK }),
      });

      const data = await readBody(res);
      if (!res.ok) {
        showError(data.error_type || 'Search Error', data.detail || 'Search failed.');
        return;
      }

      renderSearchResults(data, performance.now() - startTime);
    } catch (err) {
      showError('Network Error', err.message || 'Failed to reach search service.');
    } finally {
      setBusy(false);
    }
  }

  function revealResults(searchOnly) {
    // Hide the loader first so the scroll target does not move after scrolling
    endLoading();
    resultsWorkspace.classList.toggle('search-only', searchOnly);
    resultsWorkspace.classList.remove('hidden');
    // Clamping is measured only once the cards are laid out
    evidenceContainer.querySelectorAll('.evidence-card').forEach(addPassageToggle);
    if (effects) {
      effects.observeReveal(resultsWorkspace.querySelectorAll('.claims-section, .provenance, .evidence-card'));
    }
    if (scroller) scroller.update();
    resultsWorkspace.scrollIntoView({ behavior: smoothBehavior(), block: 'start' });
  }

  function renderSearchResults(data, totalLatencyMs) {
    answerCard.classList.add('hidden');
    abstainCard.classList.add('hidden');

    const candidates = data.candidates || [];
    const passages = data.passages || {};
    evidenceCount.textContent = candidates.length;

    renderEvidenceCards(candidates.map((c, idx) => {
      const score = c.rerank_score !== undefined && c.rerank_score !== null ? c.rerank_score : c.fusion_score;
      return {
        citation_id: `E${idx + 1}`,
        chunk_id: c.chunk_id,
        text: passages[c.chunk_id] || '(Evidence passage unavailable)',
        score: typeof score === 'number' ? score : undefined,
        document_id: c.document_id || '',
      };
    }));

    // Update Provenance
    setStat(statLatency, Math.round(totalLatencyMs), ' ms');
    setStat(statCandidates, candidates.length, '');
    statIndexId.textContent = data.index_id || activeIndexId || '--';
    statEngine.textContent = data.reranker_model_id
      ? 'BM25 + Dense + MedCPT Rerank'
      : 'BM25 + Dense (RRF)';
    revealResults(true);
  }

  // 8. Ask Handler (POST /api/v1/ask)
  async function handleAsk() {
    const question = queryInput.value.trim();
    if (!question) {
      showError('Add a question first', 'Type a biomedical question or pick an example, then ask again.');
      queryInput.focus();
      return;
    }

    const topK = parseInt(getRadio(topKGroup, '5'), 10) || 5;
    const mode = getRadio(modeGroup, 'real');
    clearResults();
    setBusy(
      true,
      mode === 'mock'
        ? 'Retrieving evidence and extracting an answer from the passages'
        : 'Retrieving evidence and writing a grounded answer, this can take a little while',
      'ask',
    );

    const startTime = performance.now();
    try {
      const res = await fetch('/api/v1/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: question, top_k: topK, mode: mode }),
      });

      const data = await readBody(res);
      if (!res.ok) {
        showError(data.error_type || 'QA Error', data.detail || 'Question answering failed.');
        return;
      }

      renderAskResults(data, performance.now() - startTime);
    } catch (err) {
      showError('Network Error', err.message || 'Failed to reach question answering service.');
    } finally {
      setBusy(false);
    }
  }

  function renderAskResults(data, totalLatencyMs) {
    // 1. Check for Abstention
    const isAbstained = data.insufficient_evidence === true || !data.answer;
    if (isAbstained) {
      abstainCard.classList.remove('hidden');
      answerCard.classList.add('hidden');
      abstainReason.textContent = data.answer ||
        'The retrieved evidence was insufficient to formulate a verified answer.';
    } else {
      abstainCard.classList.add('hidden');
      answerCard.classList.remove('hidden');
      answerContent.innerHTML = renderAnswer(data.answer);

      // Render Claims Table
      renderClaimsTable(data.claims || [], data.validation_provenance || {});
    }

    // 2. Render Evidence Cards
    const evidenceList = (data.evidence || []).map(ev => ({
      citation_id: ev.evidence_id,
      chunk_id: ev.chunk_id,
      text: ev.text,
      score: typeof ev.retrieval_score === 'number' ? ev.retrieval_score : undefined,
      document_id: ev.document_id,
    }));
    evidenceCount.textContent = evidenceList.length;
    renderEvidenceCards(evidenceList);

    // 3. Provenance & Latency
    const serverLatency = (data.stage_latencies_ms || {}).total_latency_ms;
    setStat(statLatency, Math.round(serverLatency || totalLatencyMs), ' ms');
    setStat(statCandidates, evidenceList.length, '');
    statIndexId.textContent = (data.evidence && data.evidence[0] && data.evidence[0].index_id)
      || activeIndexId || '--';
    const provider = (data.generation_provenance || {}).provider || '';
    const modelId = (data.generation_provenance || {}).model_id || '';
    if (provider.startsWith('mock')) {
      statEngine.textContent = 'Offline extractive (no LLM)';
    } else if (provider === 'gemini') {
      statEngine.textContent = `Google ${modelId || 'Gemini'}`;
    } else {
      statEngine.textContent = 'HuggingFace Qwen 2.5';
    }
    revealResults(false);
  }

  function setStat(el, value, suffix) {
    if (effects) effects.countUp(el, value, { suffix: suffix });
    else el.textContent = `${value}${suffix}`;
  }

  function renderClaimsTable(claims, validation) {
    const invalid = new Set(validation.invalid_citations || []);
    const uncited = new Set(validation.uncited_claims || []);
    claimsTableBody.innerHTML = '';
    if (!claims || claims.length === 0) {
      const emptyRow = document.createElement('tr');
      emptyRow.innerHTML = '<td colspan="3" class="text-dim">No separate claims were extracted from this answer.</td>';
      claimsTableBody.appendChild(emptyRow);
      return;
    }

    claims.forEach((c, i) => {
      const row = document.createElement('tr');
      row.style.setProperty('--i', String(i));
      const claimCitations = c.citations || [];
      const citations = claimCitations
        .map(eid => `<button type="button" class="citation-badge" data-citation="${escapeHtml(eid)}" aria-label="Show source ${escapeHtml(eid)}">${escapeHtml(eid)}</button>`)
        .join(' ');

      const isSupported = claimCitations.length > 0 &&
        !uncited.has(c.claim_id) &&
        claimCitations.every(eid => !invalid.has(eid));
      const statusBadge = isSupported
        ? '<span class="pill pill-success">Supported</span>'
        : '<span class="pill pill-muted">Unverified</span>';

      row.innerHTML = `
        <td>${escapeHtml(c.text || c.statement || '')}</td>
        <td>${statusBadge}</td>
        <td>${citations || '<span class="text-dim">None</span>'}</td>
      `;
      claimsTableBody.appendChild(row);
    });
  }

  function renderEvidenceCards(evidenceList) {
    evidenceContainer.innerHTML = '';
    if (!evidenceList || evidenceList.length === 0) {
      evidenceContainer.innerHTML = '<p class="empty-state">No passages matched this question. Try different wording or retrieve more passages.</p>';
      return;
    }

    // Scores are shown as-is; the meter compares each passage with the others in this result.
    const scores = evidenceList.map(ev => ev.score).filter(s => typeof s === 'number');
    const max = scores.length ? Math.max(...scores) : 0;
    const min = scores.length ? Math.min(...scores) : 0;

    evidenceList.forEach((ev, idx) => {
      const citationId = ev.citation_id || `E${idx + 1}`;
      const card = document.createElement('div');
      card.className = 'evidence-card';
      card.id = `evidence-${citationId}`;
      card.dataset.citation = citationId;
      card.style.setProperty('--i', String(idx));

      let scoreHtml = '';
      if (typeof ev.score === 'number') {
        const relative = max === min ? 1 : 0.15 + 0.85 * ((ev.score - min) / (max - min));
        scoreHtml = `
          <span class="score-meter" aria-hidden="true"><span style="--score:${relative.toFixed(3)}"></span></span>
          <span>Score ${ev.score.toFixed(4)}</span>`;
      }
      // document_id looks like "clinsearch:pmid:35172054"; show a short PubMed link instead
      // of the full id, and only the passage suffix of the long chunk id (full id on hover).
      const pmidMatch = /pmid:(\d+)/i.exec(ev.document_id || '');
      const docText = pmidMatch
        ? `<a href="https://pubmed.ncbi.nlm.nih.gov/${pmidMatch[1]}/" target="_blank" rel="noopener noreferrer">PMID ${pmidMatch[1]}<svg class="icon icon-sm" aria-hidden="true"><use href="#i-external"/></svg><span class="visually-hidden"> (opens PubMed in a new tab)</span></a>`
        : escapeHtml(ev.document_id || '');
      const chunkSuffix = (ev.chunk_id || '').split('__').pop();
      const chunkText = ev.chunk_id
        ? `<span title="${escapeHtml(ev.chunk_id)}">Passage ${escapeHtml(chunkSuffix)}</span>`
        : '';

      card.innerHTML = `
        <div class="evidence-header">
          <span class="evidence-badge">${escapeHtml(citationId)}</span>
          <span class="evidence-score">${scoreHtml}</span>
        </div>
        <div class="evidence-meta">
          <span>${docText}</span>
          <span>${chunkText}</span>
        </div>
        <div class="evidence-text is-clamped" id="evidence-text-${escapeHtml(citationId)}">${escapeHtml(ev.text || '')}</div>
      `;

      evidenceContainer.appendChild(card);
    });
  }

  // Long passages start clamped; a toggle appears only when text is actually cut off
  function addPassageToggle(card) {
    const text = card.querySelector('.evidence-text');
    if (!text || text.scrollHeight <= text.clientHeight + 2) {
      if (text) text.classList.remove('is-clamped');
      return;
    }
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'evidence-toggle';
    toggle.setAttribute('aria-controls', text.id);
    toggle.setAttribute('aria-expanded', 'false');
    toggle.textContent = 'Show full passage';
    toggle.addEventListener('click', () => {
      const expanded = text.classList.toggle('is-clamped') === false;
      toggle.setAttribute('aria-expanded', String(expanded));
      toggle.textContent = expanded ? 'Show less' : 'Show full passage';
    });
    card.appendChild(toggle);
  }

  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // Event Listeners
  btnSearch.addEventListener('click', handleSearch);
  btnAsk.addEventListener('click', handleAsk);
});
