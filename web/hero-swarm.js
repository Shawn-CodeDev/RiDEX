const hero = document.getElementById('top');
const toggle = document.getElementById('hero-swarm-toggle');
const motion = matchMedia('(prefers-reduced-motion: reduce)');
const SESSION_KEY = 'ridex-swarm-intro';
const duration = 4000;
const canvas = document.createElement('canvas');
canvas.className = 'hero-swarm-canvas';
canvas.setAttribute('aria-hidden', 'true');
const ctx = canvas.getContext('2d');
const arrow = new Path2D('M0 0L3 18L7.8 12.5L15.5 11.5Z');
const clamp = (value, min = 0, max = 1) => Math.max(min, Math.min(max, value));
const span = (time, start, end) => clamp((time - start) / (end - start));
const mix = (a, b, t) => a + (b - a) * t;
const ease = t => t * t * (3 - 2 * t);
const slide = (a, b, t) => ({ x: mix(a.x, b.x, t), y: mix(a.y, b.y, t) });
const tracks = [
  { label: 'Frame', color: '#a7e5d8', mode: 'media', targets: ['.hero-image'], start: 580, lengths: [1220] },
  { label: 'Type', color: '#f8ba9d', mode: 'text', targets: ['#hero-title', '.hero-tagline', '.paper-title'], start: 850, lengths: [660, 300, 340] },
  { label: 'Credits', color: '#dce7a9', mode: 'group', targets: ['.team'], start: 1680, lengths: [690] },
  { label: 'Links', color: '#b9d3f4', mode: 'group', targets: ['.hero-bottom'], start: 2310, lengths: [470] },
];
let scene;
let frame;

function box(x, y, width, height) {
  return { x, y, width, height, right: x + width, bottom: y + height };
}

function localRect(rect, origin) {
  return box(rect.left - origin.left, rect.top - origin.top, rect.width, rect.height);
}

function textRect(node, origin) {
  const range = document.createRange();
  range.selectNodeContents(node);
  return localRect(range.getBoundingClientRect(), origin);
}

// Measure only the authored hero elements; the canvas never snapshots the page.
function measure() {
  const origin = hero.getBoundingClientRect();
  const width = origin.width;
  const height = origin.height;
  const intro = tracks.map((track, index) => {
    let start = track.start + 400;
    const items = track.targets.map((selector, line) => {
      const node = hero.querySelector(selector);
      const layout = localRect(node.getBoundingClientRect(), origin);
      const bounds = track.mode === 'text' ? textRect(node, origin) : layout;
      const item = { node, layout, bounds, start, end: start + track.lengths[line] };
      start = item.end;
      return item;
    });
    const anchor = items[0].bounds;
    const margin = width < 680 ? 9 : 15;
    let outline = box(anchor.x - margin, anchor.y - 5, anchor.width + margin * 2, anchor.height + 10);
    if (track.mode === 'media') outline = box(width * .05, height * .56, width * .9, height * .34);
    if (track.label === 'Links') {
      const bounds = hero.querySelector('.hero-bottom a').getBoundingClientRect();
      const last = hero.querySelector('.hero-bottom a:last-child').getBoundingClientRect();
      outline = box(bounds.left - origin.left - 9, anchor.y - 6, last.right - bounds.left + 18, anchor.height + 12);
    }
    return { ...track, items, outline, index, end: start };
  });
  return { width, height, tracks: intro, scrollY: window.scrollY };
}

function mask(item, mode, time) {
  const progress = span(time, item.start, item.end);
  const eased = ease(progress);
  const x = mix(item.bounds.x, item.bounds.right, mode === 'text' ? progress : eased);
  item.node.style.opacity = progress === 0 ? '0' : '1';
  if (progress < 1) {
    if (mode === 'media') {
      item.node.style.clipPath = `inset(${(1 - eased) * 100}% 0 0)`;
    } else if (mode === 'text') {
      item.node.style.clipPath = `inset(-12px ${Math.max(0, item.layout.right - x)}px -12px -12px)`;
    } else {
      item.node.style.clipPath = `inset(0 0 ${(1 - eased) * 100}% 0)`;
    }
  } else if (item.node.style.clipPath) {
    item.node.style.removeProperty('clip-path');
  }
  return { x, y: item.bounds.y + item.bounds.height * .72 };
}

function guideLines(width, height, time) {
  const alpha = .14 * (1 - ease(span(time, 920, 2710)));
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = '#a5b9ad';
  const spacing = width < 680 ? 25 : 35;
  for (let x = spacing; x < width; x += spacing) {
    for (let y = 100; y < height; y += spacing) ctx.fillRect(x, y, 1.1, 1.1);
  }
  ctx.restore();
}

function marquee(rect, progress, color, alpha, width) {
  if (progress <= 0 || alpha <= 0) return;
  const w = rect.width * progress;
  const h = rect.height * progress;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 4]);
  ctx.strokeRect(rect.x, rect.y, w, h);
  ctx.setLineDash([]);
  const size = 4;
  ctx.fillStyle = color;
  for (const [x, y] of [[rect.x, rect.y], [rect.x + w, rect.y], [rect.x, rect.y + h], [rect.x + w, rect.y + h]]) {
    ctx.fillRect(x - size / 2, y - size / 2, size, size);
  }
  if (width >= 680) {
    ctx.globalAlpha *= .4;
    ctx.setLineDash([1, 6]);
    ctx.beginPath();
    ctx.moveTo(0, rect.y); ctx.lineTo(rect.x, rect.y);
    ctx.moveTo(rect.x + w, rect.y + h); ctx.lineTo(width, rect.y + h);
    ctx.stroke();
  }
  ctx.restore();
}

function cursor(track, point, alpha, writing, width, height) {
  if (alpha <= 0) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.fillStyle = track.color;
  ctx.strokeStyle = '#101512';
  ctx.lineWidth = 1.4;
  if (writing) {
    ctx.fillRect(point.x, point.y - 17, 1.5, 22);
    ctx.fillRect(point.x - 3.5, point.y - 17, 8.5, 1.5);
    ctx.fillRect(point.x - 3.5, point.y + 4, 8.5, 1.5);
  } else {
    ctx.save();
    ctx.translate(point.x, point.y);
    ctx.fill(arrow);
    ctx.stroke(arrow);
    ctx.restore();
  }
  ctx.font = '600 11px Inter, system-ui, sans-serif';
  const badgeWidth = ctx.measureText(track.label).width + 14;
  const bx = clamp(point.x + (writing ? 8 : 13), 6, width - badgeWidth - 6);
  const by = clamp(point.y + 12, 80, height - 25);
  ctx.beginPath();
  ctx.roundRect(bx, by, badgeWidth, 19, 4);
  ctx.fill();
  ctx.fillStyle = '#101512';
  ctx.textBaseline = 'middle';
  ctx.fillText(track.label, bx + 7, by + 9.5);
  ctx.restore();
}

function drawTrack(track, time, width, height) {
  const { items, outline, index, start, end, mode } = track;
  const points = items.map(item => mask(item, mode, time));
  const angle = time * .003 + index * Math.PI / 2;
  const orbit = {
    x: width * .5 + Math.cos(angle) * Math.min(width * .26, 142),
    y: height * .26 + Math.sin(angle) * 38,
  };
  const arrive = track.start - 320;
  const aim = { x: outline.x, y: outline.y };
  const drag = ease(span(time, start, start + 400));
  const corner = { x: outline.right, y: outline.bottom };
  const locked = span(time, start + 400, start + 530);
  let point = slide(orbit, aim, ease(span(time, arrive, start)));
  let writing = false;
  if (time >= start) point = slide(aim, corner, drag);
  if (time >= start + 400) {
    const line = items.findIndex(item => time <= item.end);
    const idx = line < 0 ? items.length - 1 : line;
    if (mode === 'text') {
      const previous = idx === 0 ? corner : {
        x: items[idx - 1].bounds.right,
        y: points[idx - 1].y,
      };
      point = slide(previous, points[idx], ease(span(time, items[idx].start, items[idx].start + 95)));
      writing = time < end;
    } else if (mode === 'media') {
      point = { x: corner.x, y: mix(corner.y, outline.y, ease(span(time, items[0].start, items[0].end))) };
    }
  }
  const exit = ease(span(time, end + 130, end + 800));
  point = slide(point, { x: index % 2 ? width * .1 : width * .87, y: Math.max(93, outline.y - 102) }, exit);
  const guideAlpha = mix(.86, .62, locked) * (1 - span(time, end, end + 280));
  marquee(outline, drag, track.color, guideAlpha, width);
  cursor(track, point, ease(span(time, 35 + index * 60, 250 + index * 60)) * (1 - exit), writing, width, height);
}

function buttonLabel(playing) {
  const text = playing ? 'Skip cursor intro' : 'Replay cursor intro';
  toggle.setAttribute('aria-label', text);
  toggle.title = text;
}

function finish() {
  if (!scene) return;
  cancelAnimationFrame(frame);
  for (const track of scene.tracks) {
    for (const { node } of track.items) {
      node.style.removeProperty('clip-path');
      node.style.removeProperty('opacity');
    }
  }
  delete hero.dataset.swarm;
  canvas.remove();
  scene = undefined;
  buttonLabel(false);
}

function draw(now) {
  if (!scene) return;
  const time = now - scene.begin;
  if (time >= duration) {
    finish();
    return;
  }
  const { width, height } = scene;
  ctx.clearRect(0, 0, width, height);
  guideLines(width, height, time);
  for (const track of scene.tracks) drawTrack(track, time, width, height);
  frame = requestAnimationFrame(draw);
}

function play() {
  if (scene || motion.matches || document.hidden || !ctx) return;
  scene = measure();
  const dpr = Math.min(window.devicePixelRatio, 1.5);
  canvas.width = Math.ceil(scene.width * dpr);
  canvas.height = Math.ceil(scene.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  hero.append(canvas);
  hero.dataset.swarm = 'playing';
  buttonLabel(true);
  scene.begin = performance.now();
  draw(scene.begin);
}

function firstVisit() {
  try {
    if (sessionStorage.getItem(SESSION_KEY)) return false;
    sessionStorage.setItem(SESSION_KEY, '1');
  } catch {
    // Storage can be unavailable in private or embedded contexts.
  }
  return true;
}

if (ctx) {
  toggle.hidden = motion.matches;
  toggle.addEventListener('click', () => scene ? finish() : play());
  motion.addEventListener('change', () => {
    if (motion.matches) finish();
    toggle.hidden = motion.matches;
  });
  window.addEventListener('resize', () => {
    if (!scene) return;
    const { width, height } = hero.getBoundingClientRect();
    if (Math.abs(width - scene.width) > 2 || Math.abs(height - scene.height) > 2) finish();
  }, { passive: true });
  window.addEventListener('pagehide', finish);
  window.addEventListener('scroll', () => {
    if (scene && Math.abs(window.scrollY - scene.scrollY) > 84) finish();
  }, { passive: true });
  document.addEventListener('visibilitychange', () => { if (document.hidden) finish(); });
  document.addEventListener('keydown', event => { if (event.key === 'Escape') finish(); });
  document.addEventListener('focusin', event => { if (event.target !== toggle) finish(); });
  if (!motion.matches && !document.hidden && window.scrollY < 24 &&
      (!location.hash || location.hash === '#top') && firstVisit()) play();
}
