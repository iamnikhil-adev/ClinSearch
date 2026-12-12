/**
 * ClinSearch Interactive Literature Dashboard - Vanilla ES6 Client
 */

document.addEventListener('DOMContentLoaded', () => {
  // DOM Elements
  const queryInput = document.getElementById('query-input');
  const topKSelect = document.getElementById('top-k-select');
  const modeSelect = document.getElementById('mode-select');
  const btnSearch = document.getElementById('btn-search');
  const btnAsk = document.getElementById('btn-ask');
  const btnCopyAnswer = document.getElementById('btn-copy-answer');

  // Status Badges
  const healthBadge = document.getElementById('badge-health');
  const healthText = document.getElementById('health-text');
  const indexText = document.getElementById('index-text');
  const deviceText = document.getElementById('device-text');
  const modeText = document.getElementById('mode-text');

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
  const evidencePanel = document.getElementById('evidence-panel');
  const evidenceCount = document.getElementById('evidence-count');
  const evidenceContainer = document.getElementById('evidence-cards-container');

  // Provenance Elements
  const statLatency = document.getElementById('stat-latency');
  const statCandidates = document.getElementById('stat-candidates');
  const statIndexId = document.getElementById('stat-index-id');
  const statEngine = document.getElementById('stat-engine');

  // 1. Initial Health and Stats Load
  async function fetchAppStatus() {
    try {
      const [healthRes, statsRes] = await Promise.all([
        fetch('/health'),
        fetch('/api/v1/stats'),
      ]);

      if (healthRes.ok) {
        const health = await healthRes.json();
        healthText.textContent = health.status === 'healthy' ? 'Ready' : health.status;
        healthBadge.classList.add('badge-pulse');
        indexText.textContent = health.index_id || 'unknown';
        deviceText.textContent = (health.device || 'cpu').toUpperCase();
      }

      if (statsRes.ok) {
        const stats = await statsRes.json();
        modeText.textContent = stats.generation_mode === 'mock' ? 'FAST' : 'REAL';
        if (modeSelect) {
          modeSelect.value = stats.generation_mode || 'real';
        }
      }
    } catch (err) {
      healthText.textContent = 'Offline';
      healthBadge.classList.remove('badge-pulse');
      console.warn('Could not fetch application status:', err);
    }
  }

  fetchAppStatus();

  // 2. Example Query Chips
  document.querySelectorAll('.chip').forEach(chip => {
    chip.addEventListener('click', () => {
      queryInput.value = chip.getAttribute('data-query') || '';
      queryInput.focus();
    });
  });

  // 3. UI State Helpers
  function setBusy(isBusy, message = 'Processing...') {
    if (isBusy) {
      spinnerMsg.textContent = message;
      loadingSpinner.classList.remove('hidden');
      errorBanner.classList.add('hidden');
      btnSearch.disabled = true;
      btnAsk.disabled = true;
    } else {
      loadingSpinner.classList.add('hidden');
      btnSearch.disabled = false;
      btnAsk.disabled = false;
    }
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

  function showError(title, detail) {
    errorTitle.textContent = title;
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

  // 4. Citation Click to Scroll & Highlight
  function scrollToEvidence(citationId) {
    // citationId is format "E1", "E2"
    const cardId = `evidence-${citationId}`;
    const targetCard = document.getElementById(cardId);
    if (targetCard) {
      targetCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
      targetCard.classList.add('pulse-highlight');
      setTimeout(() => {
        targetCard.classList.remove('pulse-highlight');
      }, 2100);
    }
  }

  // 5. Render Citations as Interactive Badges
  function renderAnswerTextWithCitations(rawText) {
    if (!rawText) return '';
    // Escape model output first, then turn citation markers like [E1] or E1 into badges
    return escapeHtml(rawText).replace(/\[?\b(E\d+)\b\]?/g, (match, citationId) => {
      return `<button type="button" class="citation-badge" data-citation="${citationId}">[${citationId}]</button>`;
    });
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
      navigator.clipboard.writeText(text).then(() => {
        btnCopyAnswer.textContent = 'Copied!';
        setTimeout(() => {
          btnCopyAnswer.textContent = 'Copy';
        }, 1500);
      });
    });
  }

  // 7. Search Handler (POST /api/v1/search)
  async function handleSearch() {
    const query = queryInput.value.trim();
    if (!query) {
      showError('Validation Error', 'Please enter a biomedical search query.');
      return;
    }

    const topK = parseInt(topKSelect.value, 10) || 5;
    clearResults();
    setBusy(true, 'Executing multi-stage hybrid retrieval & reranking...');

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

  function renderSearchResults(data, totalLatencyMs) {
    resultsWorkspace.classList.remove('hidden');
    answerCard.classList.add('hidden');
    abstainCard.classList.add('hidden');

    const candidates = data.candidates || [];
    const passages = data.passages || {};
    evidenceCount.textContent = candidates.length;

    renderEvidenceCards(candidates.map((c, idx) => {
      const score = c.rerank_score !== undefined ? c.rerank_score : c.fusion_score;
      return {
        citation_id: `E${idx + 1}`,
        chunk_id: c.chunk_id,
        text: passages[c.chunk_id] || '(Evidence passage unavailable)',
        score: typeof score === 'number' ? score.toFixed(4) : undefined,
        document_id: c.document_id || '',
      };
    }));

    // Update Provenance
    statLatency.textContent = `${Math.round(totalLatencyMs)} ms`;
    statCandidates.textContent = candidates.length;
    statIndexId.textContent = data.index_id || indexText.textContent;
    statEngine.textContent = data.reranker_model_id
      ? 'BM25 + Dense + MedCPT Rerank'
      : 'BM25 + Dense (RRF)';
  }

  // 8. Ask Handler (POST /api/v1/ask)
  async function handleAsk() {
    const question = queryInput.value.trim();
    if (!question) {
      showError('Validation Error', 'Please enter a biomedical question.');
      return;
    }

    const topK = parseInt(topKSelect.value, 10) || 5;
    const mode = modeSelect.value || 'real';
    clearResults();
    setBusy(true, 'Retrieving evidence, reranking passages, and synthesizing answer...');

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
    resultsWorkspace.classList.remove('hidden');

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
      answerContent.innerHTML = renderAnswerTextWithCitations(data.answer);

      // Render Claims Table
      renderClaimsTable(data.claims || [], data.validation_provenance || {});
    }

    // 2. Render Evidence Cards
    const evidenceList = (data.evidence || []).map(ev => ({
      citation_id: ev.evidence_id,
      chunk_id: ev.chunk_id,
      text: ev.text,
      score: typeof ev.retrieval_score === 'number' ? ev.retrieval_score.toFixed(4) : undefined,
      document_id: ev.document_id,
    }));
    evidenceCount.textContent = evidenceList.length;
    renderEvidenceCards(evidenceList);

    // 3. Provenance & Latency
    const serverLatency = (data.stage_latencies_ms || {}).total_latency_ms;
    statLatency.textContent = serverLatency
      ? `${Math.round(serverLatency)} ms`
      : `${Math.round(totalLatencyMs)} ms`;
    statCandidates.textContent = evidenceList.length;
    statIndexId.textContent = (data.evidence && data.evidence[0] && data.evidence[0].index_id)
      || indexText.textContent;
    const provider = (data.generation_provenance || {}).provider || '';
    const modelId = (data.generation_provenance || {}).model_id || '';
    if (provider.startsWith('mock')) {
      statEngine.textContent = 'Offline extractive (no LLM)';
    } else if (provider === 'gemini') {
      statEngine.textContent = `Google ${modelId || 'Gemini'}`;
    } else {
      statEngine.textContent = 'HuggingFace Qwen 2.5';
    }
  }

  function renderClaimsTable(claims, validation) {
    const invalid = new Set(validation.invalid_citations || []);
    const uncited = new Set(validation.uncited_claims || []);
    claimsTableBody.innerHTML = '';
    if (!claims || claims.length === 0) {
      const emptyRow = document.createElement('tr');
      emptyRow.innerHTML = '<td colspan="3" class="text-dim">No discrete claims extracted.</td>';
      claimsTableBody.appendChild(emptyRow);
      return;
    }

    claims.forEach(c => {
      const row = document.createElement('tr');
      const claimCitations = c.citations || [];
      const citations = claimCitations
        .map(eid => `<button type="button" class="citation-badge" data-citation="${escapeHtml(eid)}">[${escapeHtml(eid)}]</button>`)
        .join(' ');

      const isSupported = claimCitations.length > 0 &&
        !uncited.has(c.claim_id) &&
        claimCitations.every(eid => !invalid.has(eid));
      const statusBadge = isSupported
        ? '<span class="pill pill-success">Supported</span>'
        : '<span class="pill">Unverified</span>';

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
      evidenceContainer.innerHTML = '<p class="text-dim">No evidence passages retrieved.</p>';
      return;
    }

    evidenceList.forEach((ev, idx) => {
      const citationId = ev.citation_id || `E${idx + 1}`;
      const card = document.createElement('div');
      card.className = 'evidence-card';
      card.id = `evidence-${citationId}`;

      const scoreText = ev.score !== undefined ? `Score: ${ev.score}` : '';
      // document_id looks like "clinsearch:pmid:35172054"; show a short PubMed link instead
      // of the full id, and only the passage suffix of the long chunk id (full id on hover).
      const pmidMatch = /pmid:(\d+)/i.exec(ev.document_id || '');
      const docText = pmidMatch
        ? `<a href="https://pubmed.ncbi.nlm.nih.gov/${pmidMatch[1]}/" target="_blank" rel="noopener noreferrer">PMID ${pmidMatch[1]}</a>`
        : escapeHtml(ev.document_id || '');
      const chunkSuffix = (ev.chunk_id || '').split('__').pop();
      const chunkText = ev.chunk_id
        ? `<span title="${escapeHtml(ev.chunk_id)}">Passage ${escapeHtml(chunkSuffix)}</span>`
        : '';

      card.innerHTML = `
        <div class="evidence-header">
          <span class="evidence-badge">[${escapeHtml(citationId)}]</span>
          <span class="evidence-score">${scoreText}</span>
        </div>
        <div class="evidence-meta">
          <span>${docText}</span>
          <span>${chunkText}</span>
        </div>
        <div class="evidence-text">${escapeHtml(ev.text || '')}</div>
      `;

      evidenceContainer.appendChild(card);
    });
  }

  function escapeHtml(str) {
    if (!str) return '';
    return str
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
