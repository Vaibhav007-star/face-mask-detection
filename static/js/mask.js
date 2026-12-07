import { MaskSpace3D } from '/static/js/mask3d.js';

const BOX_COLORS = {
  with_mask: '#34d399',
  without_mask: '#f43f5e',
  mask_weared_incorrect: '#f59e0b',
};

let space3d = null;
let images = [];

async function init() {
  space3d = new MaskSpace3D(
    document.getElementById('mask3d'),
    (msg) => { document.getElementById('hover3d').textContent = msg; }
  );

  const [m, imgs, sp] = await Promise.all([
    fetch('/api/metrics').then((r) => r.json()),
    fetch('/api/images').then((r) => r.json()),
    fetch('/api/space3d').then((r) => r.json()),
  ]);

  images = imgs;
  document.getElementById('kpiImgs').textContent = m.total_images.toLocaleString();
  document.getElementById('kpiFaces').textContent = m.total_faces.toLocaleString();
  document.getElementById('kpiAcc').textContent = `${(m.accuracy * 100).toFixed(1)}%`;
  document.getElementById('kpiF1').textContent = m.macro_f1.toFixed(3);

  space3d.renderCrops(sp);

  const list = document.getElementById('imgList');
  list.innerHTML = images.map((im, i) => `
    <button type="button" class="img-btn" data-idx="${i}">${im.filename} (${im.boxes.length} faces)</button>
  `).join('');
  list.querySelectorAll('.img-btn').forEach((b) => {
    b.addEventListener('click', () => showImage(Number(b.dataset.idx), b));
  });

  document.getElementById('uploadInput').addEventListener('change', (e) => uploadPhoto(e.target.files[0]));
  document.getElementById('themeBtn').addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  });

  if (images.length) showImage(0, list.querySelector('.img-btn'));
}

function showImage(idx, btn) {
  document.querySelectorAll('.img-btn').forEach((b) => b.classList.remove('active'));
  btn?.classList.add('active');
  const im = images[idx];
  document.getElementById('imgTitle').textContent = `${im.filename} · ${im.boxes.length} faces`;
  document.getElementById('faceImg').src = `/api/image/${im.filename}`;
  drawBoxes(im.width, im.height, im.boxes);
}

async function uploadPhoto(file) {
  if (!file) return;
  document.getElementById('faceImg').src = URL.createObjectURL(file);
  const form = new FormData();
  form.append('file', file);
  const res = await fetch('/api/detect', { method: 'POST', body: form }).then((r) => r.json());
  document.getElementById('imgTitle').textContent = `${file.name} · ${res.detections.length} detected`;
  drawBoxes(res.width, res.height, res.detections);
}

function drawBoxes(w, h, boxes) {
  const svg = document.getElementById('faceSvg');
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
  svg.innerHTML = (boxes || []).map((b) => {
    const [x1, y1, x2, y2] = b.bbox;
    const col = BOX_COLORS[b.label] || '#22d3ee';
    return `<rect x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}" fill="none" stroke="${col}" stroke-width="2.5"></rect>`;
  }).join('');
}

init();
