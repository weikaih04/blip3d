(() => {
  const TAB_LABELS = {
    image: 'Image to 3D',
    text: 'Text to 3D',
    multiview: 'Multi-View to 3D',
  };

  let data = null;
  let activeTab = 'image';
  let activeItem = null;
  let activeEnv = 'neon';
  let autoRotate = true;

  const featuredTag = document.getElementById('featured-tag');
  const featuredTitle = document.getElementById('featured-title');
  const featuredNote = document.getElementById('featured-note');
  const featuredCond = document.getElementById('featured-condition');
  const stageEl = document.getElementById('comparison-stage');
  const galleryGrid = document.getElementById('gallery-grid');

  function envUrl(name) {
    return `assets/hdri/${name}.hdr`;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function applyGlobalLighting() {
    const url = envUrl(activeEnv);
    document.querySelectorAll('model-viewer').forEach((mv) => {
      mv.setAttribute('environment-image', url);
    });
  }

  function applyAutoRotate() {
    document.querySelectorAll('#comparison-stage model-viewer').forEach((mv) => {
      if (autoRotate) mv.setAttribute('auto-rotate', '');
      else mv.removeAttribute('auto-rotate');
    });
  }

  function wireStageSync() {
    const viewers = Array.from(stageEl.querySelectorAll('model-viewer'));
    if (viewers.length < 2) return;
    let syncing = false;
    viewers.forEach((src) => {
      src.addEventListener('camera-change', (e) => {
        if (syncing || e.detail.source !== 'user-interaction') return;
        syncing = true;
        const o = src.getCameraOrbit();
        const orbitStr = `${o.theta}rad ${o.phi}rad ${o.radius}m`;
        viewers.forEach((dst) => {
          if (dst !== src) {
            dst.cameraOrbit = orbitStr;
            dst.jumpCameraToGoal();
          }
        });
        requestAnimationFrame(() => { syncing = false; });
      });
    });
  }

  function selectExample(item, tabKey) {
    activeItem = item;
    featuredTag.textContent = TAB_LABELS[tabKey] || tabKey;
    featuredTitle.textContent = item.title;
    if (featuredNote) {
      featuredNote.textContent = item.note || '';
      featuredNote.style.display = item.note ? '' : 'none';
    }

    // Render input condition
    if (tabKey === 'text') {
      featuredCond.innerHTML = `
        <div class="prompt-box">
          <span class="prompt-label">Paper Compositional Prompt</span>
          “${escapeHtml(item.prompt)}”
        </div>`;
    } else if (item.inputs && item.inputs.length > 0) {
      const label = item.inputs.length === 1 ? 'Input Image' : `${item.inputs.length} Unposed Views`;
      const labels = item.input_labels || [];
      const hi = typeof item.highlight_input === 'number' ? item.highlight_input : -1;
      const imgs = item.inputs
        .map((src, i) => {
          const cap = labels[i] ? `<span class="cond-thumb-cap">${escapeHtml(labels[i])}</span>` : '';
          const cls = i === hi ? 'cond-thumb-wrap is-target' : 'cond-thumb-wrap';
          return `<div class="${cls}"><img src="${src}" alt="Input ${i + 1}" />${cap}</div>`;
        })
        .join('');
      featuredCond.innerHTML = `
        <div class="cond-thumbs">
          <span class="prompt-label" style="margin:0 4px 0 0">${label}</span>
          ${imgs}
        </div>`;
    } else {
      featuredCond.innerHTML = '';
    }

    // Render synchronized comparison viewers
    const models = item.models && item.models.length > 0
      ? item.models
      : [{ name: 'BLIP-3D (Ours)', tag: 'Ours', accent: true, model: item.model, size_mb: item.size_mb, poster: item.poster }];

    const cols = Math.min(3, Math.max(1, models.length));
    stageEl.className = `comparison-stage cols-${cols}`;
    const defaultOrbit = item.orbit || (tabKey === 'multiview' ? '22deg 74deg auto' : '32deg 74deg auto');

    stageEl.innerHTML = models
      .map((m) => `
        <div class="model-panel ${m.accent ? 'is-ours' : ''}">
          <div class="model-panel-head">
            <div class="model-panel-name">
              <span>${escapeHtml(m.name)}</span>
            </div>
            <span class="task-tag ${m.accent ? '' : 'task-tag-accent'}">${escapeHtml(m.tag || '')}</span>
          </div>
          <div class="model-panel-viewer">
            <model-viewer
              src="${m.model}"
              ${m.poster ? `poster="${m.poster}"` : ''}
              camera-controls
              ${autoRotate ? 'auto-rotate' : ''}
              auto-rotate-delay="1200"
              rotation-per-second="18deg"
              environment-image="${envUrl(activeEnv)}"
              tone-mapping="agx"
              exposure="1.0"
              shadow-intensity="0.75"
              shadow-softness="0.85"
              interaction-prompt="none"
              camera-orbit="${defaultOrbit}">
            </model-viewer>
          </div>
          <div class="model-panel-foot">
            <span class="size-tag">${m.size_mb} MB GLB</span>
            <a class="dl-mini" href="${m.model}" download>Download GLB ↓</a>
          </div>
        </div>`)
      .join('');

    wireStageSync();

    galleryGrid.querySelectorAll('.item-card').forEach((c) => {
      c.classList.toggle('selected', c.dataset.id === item.id);
    });
  }

  function renderGrid(tabKey) {
    activeTab = tabKey;
    const items = data[tabKey] || [];
    galleryGrid.innerHTML = '';

    items.forEach((item) => {
      const card = document.createElement('article');
      card.className = 'item-card';
      card.dataset.id = item.id;

      const pipHtml =
        item.inputs && item.inputs.length > 0
          ? `<div class="card-input-pip">${item.inputs
              .slice(0, 4)
              .map((src) => `<img src="${src}" alt="Input" loading="lazy" />`)
              .join('')}</div>`
          : '';

      const nModels = item.models ? item.models.length : 1;
      const cmpLabel = nModels > 1 ? `Compare ${nModels} Models ⇄` : 'Inspect 3D ↻';

      card.innerHTML = `
        <div class="card-media">
          <img class="card-poster" src="${item.poster}" alt="${escapeHtml(item.title)}" loading="lazy" />
          ${pipHtml}
          <span class="card-3d-btn">${cmpLabel}</span>
        </div>
        <div class="card-body">
          <div class="card-title-row">
            <h4 class="card-title">${escapeHtml(item.title)}</h4>
            <span class="size-tag">${nModels} models</span>
          </div>
          ${item.prompt ? `<p class="card-prompt">“${escapeHtml(item.prompt)}”</p>` : ''}
        </div>`;

      card.addEventListener('click', () => {
        selectExample(item, tabKey);
        document.querySelector('.condition-bar').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      });

      galleryGrid.appendChild(card);
    });

    if (items.length > 0) {
      selectExample(items[0], tabKey);
    }
  }

  // Tabs
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => {
        b.classList.toggle('active', b === btn);
        b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
      });
      renderGrid(btn.dataset.tab);
    });
  });

  // Lighting switcher
  document.querySelectorAll('.env-switcher .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeEnv = btn.dataset.env;
      document.querySelectorAll('.env-switcher .pill-btn').forEach((b) => b.classList.toggle('active', b === btn));
      applyGlobalLighting();
    });
  });

  // Auto-rotate toggle
  const rotBtn = document.getElementById('toggle-rotate');
  rotBtn.addEventListener('click', () => {
    autoRotate = !autoRotate;
    rotBtn.classList.toggle('active', autoRotate);
    rotBtn.textContent = `Auto-Rotate: ${autoRotate ? 'On' : 'Off'}`;
    applyAutoRotate();
  });

  // Reset all stage cameras
  document.getElementById('featured-reset').addEventListener('click', () => {
    const orb = (activeItem && activeItem.orbit) || (activeTab === 'multiview' ? '22deg 74deg auto' : '32deg 74deg auto');
    stageEl.querySelectorAll('model-viewer').forEach((mv) => {
      mv.cameraOrbit = orb;
      mv.fieldOfView = 'auto';
    });
  });

  // Copy BibTeX
  const copyBtn = document.getElementById('copy-bib');
  copyBtn.addEventListener('click', async () => {
    const txt = document.getElementById('bibtex-code').innerText;
    try {
      await navigator.clipboard.writeText(txt);
      copyBtn.textContent = 'Copied!';
      setTimeout(() => { copyBtn.textContent = 'Copy BibTeX'; }, 1800);
    } catch {
      copyBtn.textContent = 'Select & Copy';
    }
  });

  fetch('assets/data/examples.json')
    .then((r) => r.json())
    .then((json) => {
      data = json;
      renderGrid('image');
    });
})();
