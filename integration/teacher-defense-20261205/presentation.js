(() => {
  'use strict';
  const slides = [...document.querySelectorAll('.slide')];
  const dialog = document.getElementById('image-viewer');
  const largeImage = document.getElementById('viewer-image');
  const label = document.getElementById('image-label');
  const download = document.getElementById('download-native');
  const galleries = new Map();
  let slideIndex = 0;
  let openedGallery = null;
  let imageIndex = 0;
  let lastTrigger = null;
  let controlsTimer;

  function addPhoto(parent, asset, title, gallery, row, column) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'photo';
    button.setAttribute('aria-label', title + '，查看大图');
    const image = document.createElement('img');
    image.src = asset.preview;
    image.alt = title;
    image.loading = 'eager';
    image.decoding = 'async';
    button.append(image);
    const record = { ...asset, title, row, column, button };
    const index = gallery.length;
    gallery.push(record);
    button.addEventListener('click', () => {
      lastTrigger = button;
      openedGallery = gallery;
      imageIndex = index;
      renderLargeImage();
      dialog.showModal();
      document.getElementById('viewer-close').focus();
    });
    parent.append(button);
  }

  for (const grid of document.querySelectorAll('.face-grid')) {
    const source = window.DEFENSE_FACES.find(v => v.person === grid.dataset.person && v.kind === grid.dataset.kind);
    const columns = grid.dataset.cols.split(',').map(Number);
    const routes = grid.dataset.routes.split(',');
    const names = grid.dataset.labels.split('|');
    const titles = source.kind === 'age'
      ? ['原照', '同龄重建', '请求 20 岁', '请求 40 岁', '请求 60 岁', '请求 75 岁']
      : ['原照', '强度 +5', '强度 +7.5', '强度 +10'];
    grid.style.setProperty('--columns', columns.length);
    const gallery = [];
    galleries.set(grid.closest('.slide'), gallery);
    grid.append(document.createElement('div'));
    columns.forEach(column => {
      const heading = document.createElement('div');
      heading.className = 'column-label';
      heading.textContent = titles[column];
      grid.append(heading);
    });
    routes.forEach((route, rowIndex) => {
      const row = source.rows.find(v => v.route === route);
      const heading = document.createElement('div');
      heading.className = 'row-label';
      heading.textContent = names[rowIndex];
      grid.append(heading);
      columns.forEach((column, columnIndex) => addPhoto(grid, row.images[column], names[rowIndex].replace(/\s+/g, ' ') + ' · ' + titles[column], gallery, rowIndex, columnIndex));
    });
  }

  const candidates = document.querySelector('.candidate-grid');
  const candidateGallery = [];
  galleries.set(candidates.closest('.slide'), candidateGallery);
  window.DEFENSE_CANDIDATES.forEach((row, rowIndex) => {
    const heading = document.createElement('div');
    heading.className = 'candidate-route';
    heading.textContent = row.route;
    candidates.append(heading);
    row.images.forEach((asset, column) => {
      const figure = document.createElement('figure');
      figure.className = 'candidate-item';
      const condition = asset.condition.startsWith('scale_') ? '强度 ' + asset.condition.slice(6) : '年龄组 ' + asset.condition.slice(6);
      addPhoto(figure, asset, row.route + ' · ' + condition, candidateGallery, rowIndex, column);
      const caption = document.createElement('figcaption');
      caption.textContent = condition;
      figure.append(caption);
      candidates.append(figure);
    });
  });

  function renderLargeImage() {
    const item = openedGallery[imageIndex];
    label.textContent = item.title;
    largeImage.alt = item.title;
    largeImage.src = item.full;
    download.href = item.full;
    dialog.dataset.row = item.row;
    dialog.dataset.column = item.column;
    dialog.dataset.index = imageIndex;
  }

  function moveImage(direction) {
    if (!openedGallery) return;
    const current = openedGallery[imageIndex];
    if (direction === 'left' || direction === 'right') {
      imageIndex = (imageIndex + (direction === 'left' ? -1 : 1) + openedGallery.length) % openedGallery.length;
    } else {
      const rows = Math.max(...openedGallery.map(v => v.row)) + 1;
      const nextRow = (current.row + (direction === 'up' ? -1 : 1) + rows) % rows;
      imageIndex = openedGallery.findIndex(v => v.row === nextRow && v.column === current.column);
    }
    renderLargeImage();
  }

  document.getElementById('viewer-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('close', () => { lastTrigger?.focus({ preventScroll: true }); });
  dialog.querySelectorAll('[data-move]').forEach(button => button.addEventListener('click', () => moveImage(button.dataset.move)));

  function resize() {
    document.documentElement.style.setProperty('--scale', Math.min(innerWidth / 1600, innerHeight / 900));
  }
  window.addEventListener('resize', resize);
  resize();

  function showSlide(next, updateHash = true) {
    slideIndex = Math.max(0, Math.min(next, slides.length - 1));
    slides.forEach((slide, index) => {
      slide.classList.toggle('active', index === slideIndex);
      slide.setAttribute('aria-hidden', index === slideIndex ? 'false' : 'true');
    });
    document.getElementById('page-count').textContent = `${slideIndex + 1} / ${slides.length}`;
    document.title = '时空镜 · ' + slides[slideIndex].dataset.title;
    if (updateHash) history.replaceState(null, '', '#' + (slideIndex + 1));
    document.getElementById('presentation').scrollTop = 0;
  }

  function revealControls() {
    document.body.classList.add('controls-visible');
    clearTimeout(controlsTimer);
    controlsTimer = setTimeout(() => document.body.classList.remove('controls-visible'), 1800);
  }
  document.addEventListener('pointermove', revealControls, { passive: true });
  document.addEventListener('pointerdown', e => { if (!e.target.closest('.photo') && !dialog.open) revealControls(); }, { passive: true });
  document.getElementById('previous').onclick = () => showSlide(slideIndex - 1);
  document.getElementById('next').onclick = () => showSlide(slideIndex + 1);
  document.getElementById('fullscreen').onclick = async () => {
    try {
      if (!document.fullscreenElement) await document.documentElement.requestFullscreen();
      else await document.exitFullscreen();
    } catch { /* Browser full-screen shortcut remains available. */ }
  };

  document.addEventListener('keydown', e => {
    if (dialog.open) {
      const direction = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down' }[e.key];
      if (direction) { e.preventDefault(); moveImage(direction); }
      return;
    }
    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); showSlide(slideIndex + 1); }
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); showSlide(slideIndex - 1); }
    else if (e.key === 'Home') { e.preventDefault(); showSlide(0); }
    else if (e.key === 'End') { e.preventDefault(); showSlide(slides.length - 1); }
    else if (e.key.toLowerCase() === 'f') document.getElementById('fullscreen').click();
  });

  let touchStart = null;
  document.addEventListener('touchstart', e => {
    if (e.target.closest('.photo, button, a')) { touchStart = null; return; }
    touchStart = { x: e.changedTouches[0].clientX, y: e.changedTouches[0].clientY };
  }, { passive: true });
  document.addEventListener('touchend', e => {
    if (!touchStart) return;
    const dx = e.changedTouches[0].clientX - touchStart.x;
    const dy = e.changedTouches[0].clientY - touchStart.y;
    touchStart = null;
    if (dialog.open && Math.max(Math.abs(dx), Math.abs(dy)) > 55) moveImage(Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? 'right' : 'left') : (dy < 0 ? 'down' : 'up'));
    else if (!dialog.open && Math.abs(dx) > 65 && Math.abs(dx) > Math.abs(dy) * 1.5) showSlide(slideIndex + (dx < 0 ? 1 : -1));
  }, { passive: true });

  function fromHash() {
    const requested = Number(location.hash.slice(1));
    showSlide(Number.isInteger(requested) && requested > 0 ? requested - 1 : 0, false);
  }
  window.addEventListener('hashchange', fromHash);
  fromHash();
})();
