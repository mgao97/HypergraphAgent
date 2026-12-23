/** Animated hypergraph backdrop: translucent multi-node hyperedges + nodes. */
import { sampleHypergraph, convexHull } from './cloud-geometry.js';

const TAU = Math.PI * 2;
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

/**
 * @param {HTMLCanvasElement} canvas
 * @param {{onReady?: () => void}} options
 */
export function createPointCloud(canvas, { onReady } = {}) {
  let cleanup = () => {};
  try {
    if (!canvas || typeof canvas.getContext !== 'function') return null;
    const document = canvas.ownerDocument;
    const window = document?.defaultView;
    if (!window || typeof window.requestAnimationFrame !== 'function') return null;
    const context = canvas.getContext('2d', { alpha: true });
    if (!context) return null;

    const originalSize = [canvas.width, canvas.height];
    const media = typeof window.matchMedia === 'function'
      ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    const graph = sampleHypergraph({ nodeCount: 240, edgeCount: 40 });
    const { nodes, hyperedges } = graph;
    const nodeCount = nodes.length;
    const screenX = new Float32Array(nodeCount);
    const screenY = new Float32Array(nodeCount);
    const depth = new Float32Array(nodeCount);
    const radius = new Float32Array(nodeCount);
    const offsetX = new Float32Array(nodeCount);
    const offsetY = new Float32Array(nodeCount);
    const velocityX = new Float32Array(nodeCount);
    const velocityY = new Float32Array(nodeCount);
    const disposers = [];
    const hardware = Number(window.navigator?.hardwareConcurrency) || 8;
    const memory = Number(window.navigator?.deviceMemory) || 8;
    const constrained = hardware <= 4 || memory <= 4;

    let destroyed = false;
    let ready = false;
    let paused = false;
    let reduced = Boolean(media?.matches);
    let intersecting = true;
    let frame = 0;
    let width = 0;
    let height = 0;
    let dpr = 1;
    let elapsed = 0;
    let previous = 0;
    let palette;

    const listen = (target, name, callback, options) => {
      target.addEventListener(name, callback, options);
      disposers.push(() => target.removeEventListener(name, callback, options));
    };
    const stop = () => {
      if (frame) window.cancelAnimationFrame(frame);
      frame = 0;
      previous = 0;
    };
    const pointer = { x: 0, y: 0, targetX: 0, targetY: 0, tiltX: 0, tiltY: 0, inside: false };
    const resetPointer = () => {
      pointer.inside = false;
      pointer.targetX = 0;
      pointer.targetY = 0;
    };
    const resetDisplacement = () => {
      pointer.tiltX = 0;
      pointer.tiltY = 0;
      offsetX.fill(0);
      offsetY.fill(0);
      velocityX.fill(0);
      velocityY.fill(0);
    };
    const canDraw = () => !destroyed && width > 0 && height > 0 && !document.hidden && intersecting;
    const canAnimate = () => canDraw() && !paused && !reduced;
    const schedule = () => {
      if (!frame && canDraw()) frame = window.requestAnimationFrame(tick);
    };
    const updateTheme = () => {
      const dark = document.documentElement.getAttribute('data-theme') === 'dark';
      palette = dark
        ? {
          edge: ['rgba(118,168,255,.16)', 'rgba(131,227,237,.14)', 'rgba(196,181,253,.15)'],
          edgeStroke: ['rgba(118,168,255,.38)', 'rgba(131,227,237,.34)', 'rgba(196,181,253,.36)'],
          node: ['#9ec0ff', '#7ee7ef', '#d8cfff'],
          glow: '66,126,242',
        }
        : {
          edge: ['rgba(49,102,186,.13)', 'rgba(24,139,159,.12)', 'rgba(99,102,241,.11)'],
          edgeStroke: ['rgba(49,102,186,.34)', 'rgba(24,139,159,.32)', 'rgba(79,70,229,.30)'],
          node: ['#3166ba', '#188b9f', '#4f46e5'],
          glow: '99,157,220',
        };
      schedule();
    };
    const checkViewport = () => {
      const rect = canvas.getBoundingClientRect();
      intersecting = rect.bottom > 0 && rect.right > 0
        && rect.top < window.innerHeight && rect.left < window.innerWidth;
      if (!intersecting) stop();
      else schedule();
    };
    const resize = () => {
      if (destroyed) return;
      const rect = canvas.getBoundingClientRect();
      width = Math.max(0, rect.width);
      height = Math.max(0, rect.height);
      dpr = clamp(Number(window.devicePixelRatio) || 1, 1, 2);
      const pixelWidth = Math.round(width * dpr);
      const pixelHeight = Math.round(height * dpr);
      if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
      if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
      checkViewport();
      if (!width || !height) stop();
      else schedule();
    };

    function softHullPath(hull) {
      if (hull.length === 1) {
        context.moveTo(hull[0].x + 18, hull[0].y);
        context.arc(hull[0].x, hull[0].y, 18, 0, TAU);
        return;
      }
      if (hull.length === 2) {
        const [a, b] = hull;
        const mx = (a.x + b.x) / 2;
        const my = (a.y + b.y) / 2;
        const dx = b.x - a.x;
        const dy = b.y - a.y;
        const len = Math.hypot(dx, dy) || 1;
        const px = (-dy / len) * 16;
        const py = (dx / len) * 16;
        context.moveTo(a.x + px, a.y + py);
        context.quadraticCurveTo(mx + px * 1.2, my + py * 1.2, b.x + px, b.y + py);
        context.quadraticCurveTo(mx - px * 1.2, my - py * 1.2, a.x - px, a.y - py);
        context.closePath();
        return;
      }
      // Inflate hull slightly and round corners so hyperedges read as soft sets.
      let cx = 0;
      let cy = 0;
      for (const p of hull) {
        cx += p.x;
        cy += p.y;
      }
      cx /= hull.length;
      cy /= hull.length;
      const padded = hull.map(p => {
        const dx = p.x - cx;
        const dy = p.y - cy;
        const dist = Math.hypot(dx, dy) || 1;
        const pad = 18 + Math.min(22, dist * 0.18);
        return { x: cx + dx + (dx / dist) * pad, y: cy + dy + (dy / dist) * pad };
      });
      const count = padded.length;
      for (let i = 0; i < count; i += 1) {
        const prev = padded[(i - 1 + count) % count];
        const curr = padded[i];
        const next = padded[(i + 1) % count];
        const mx1 = (prev.x + curr.x) / 2;
        const my1 = (prev.y + curr.y) / 2;
        const mx2 = (curr.x + next.x) / 2;
        const my2 = (curr.y + next.y) / 2;
        if (i === 0) context.moveTo(mx1, my1);
        context.quadraticCurveTo(curr.x, curr.y, mx2, my2);
      }
      context.closePath();
    }

    function render(dt, animate) {
      const follow = animate ? 1 - Math.exp(-dt * 9) : 0;
      pointer.tiltX += (pointer.targetX - pointer.tiltX) * follow;
      pointer.tiltY += (pointer.targetY - pointer.tiltY) * follow;
      const pitch = 0.18 + Math.sin(elapsed * 0.11) * 0.05 - pointer.tiltY * 0.22;
      const yaw = 0.1 + Math.sin(elapsed * 0.09) * 0.1 + pointer.tiltX * 0.32;
      const roll = -0.06 + Math.sin(elapsed * 0.07) * 0.04;
      const cp = Math.cos(pitch);
      const sp = Math.sin(pitch);
      const cy = Math.cos(yaw);
      const sy = Math.sin(yaw);
      const cr = Math.cos(roll);
      const sr = Math.sin(roll);
      const scaleX = width * 0.36;
      const scaleY = height * 0.38;
      const centerX = width * 0.5 + pointer.tiltX * 8;
      const centerY = height * 0.52 + Math.sin(elapsed * 0.28) * 5 + pointer.tiltY * 6;
      const breathing = Math.sin(elapsed * 0.22) * 0.015;
      const influence = clamp(Math.min(width, height) * 0.22, 72, 140);
      const step = dt * 60;
      const damping = Math.exp(-dt * 7.5);
      const dotScale = clamp(Math.min(width, height) / 700, 0.85, 1.3);
      const edgePulse = 0.92 + Math.sin(elapsed * 0.35) * 0.08;

      for (let i = 0; i < nodeCount; i += 1) {
        const point = nodes[i];
        const x = point.x * (1 + breathing);
        const y = point.y * (1 + breathing * 0.7);
        const z = point.z + breathing * 0.2;
        const y1 = y * cp - z * sp;
        const z1 = y * sp + z * cp;
        const x2 = x * cy + z1 * sy;
        const z2 = -x * sy + z1 * cy;
        const x3 = x2 * cr - y1 * sr;
        const y3 = x2 * sr + y1 * cr;
        const perspective = 4.6 / (4.6 - z2);
        const px = centerX + x3 * scaleX * perspective;
        const py = centerY + y3 * scaleY * perspective;
        if (animate) {
          let forceX = 0;
          let forceY = 0;
          if (pointer.inside) {
            const dx = px + offsetX[i] - pointer.x;
            const dy = py + offsetY[i] - pointer.y;
            const distance = Math.hypot(dx, dy);
            if (distance > 0.01 && distance < influence) {
              const force = (1 - distance / influence) ** 2 * 1.1;
              forceX = (dx / distance) * force;
              forceY = (dy / distance) * force;
            }
          }
          velocityX[i] = (velocityX[i] + (forceX - offsetX[i] * 0.03) * step) * damping;
          velocityY[i] = (velocityY[i] + (forceY - offsetY[i] * 0.03) * step) * damping;
          offsetX[i] = clamp(offsetX[i] + velocityX[i] * step, -24, 24);
          offsetY[i] = clamp(offsetY[i] + velocityY[i] * step, -24, 24);
        }
        const near = clamp((z2 + 1.2) / 2.4, 0, 1);
        screenX[i] = px + offsetX[i];
        screenY[i] = py + offsetY[i];
        depth[i] = near;
        radius[i] = (1.4 + point.weight * 1.5 + near * 1.2) * dotScale * perspective;
      }

      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.clearRect(0, 0, width, height);
      const glow = context.createRadialGradient(centerX, centerY, 0, centerX, centerY, Math.max(width, height) * 0.52);
      glow.addColorStop(0, `rgba(${palette.glow},.04)`);
      glow.addColorStop(1, `rgba(${palette.glow},0)`);
      context.fillStyle = glow;
      context.fillRect(0, 0, width, height);

      // Hyperedges first (sets of nodes), so the structure reads as a hypergraph.
      const edgeLimit = constrained ? Math.min(hyperedges.length, 28) : hyperedges.length;
      for (let e = 0; e < edgeLimit; e += 1) {
        const edge = hyperedges[e];
        const pts = edge.members.map(index => ({
          x: screenX[index],
          y: screenY[index],
          depth: depth[index],
        }));
        const hull = convexHull(pts);
        if (!hull.length) continue;
        const avgDepth = pts.reduce((sum, p) => sum + p.depth, 0) / pts.length;
        context.beginPath();
        softHullPath(hull);
        context.fillStyle = palette.edge[edge.tone];
        context.globalAlpha = (0.55 + avgDepth * 0.45) * edgePulse;
        context.fill();
        context.strokeStyle = palette.edgeStroke[edge.tone];
        context.lineWidth = 1.2 + avgDepth;
        context.globalAlpha = 0.7 + avgDepth * 0.3;
        context.stroke();
      }
      context.globalAlpha = 1;

      // Nodes on top.
      for (let i = 0; i < nodeCount; i += 1) {
        const tone = i % 11 === 0 ? 2 : (nodes[i].cluster % 2 === 0 ? 0 : 1);
        context.fillStyle = palette.node[tone];
        context.globalAlpha = 0.35 + depth[i] * 0.55;
        context.beginPath();
        context.arc(screenX[i], screenY[i], radius[i], 0, TAU);
        context.fill();
      }
      context.globalAlpha = 1;

      if (!ready) {
        ready = true;
        if (typeof onReady === 'function') onReady();
      }
    }

    function tick(time) {
      frame = 0;
      if (!canDraw()) return;
      const animate = canAnimate();
      const dt = previous ? clamp((time - previous) / 1000, 0.001, 0.04) : 1 / 60;
      previous = animate ? time : 0;
      if (animate) elapsed += dt;
      try {
        render(dt, animate);
      } catch {
        cleanup();
        return;
      }
      if (animate) schedule();
    }

    cleanup = () => {
      if (destroyed) return;
      destroyed = true;
      stop();
      for (const dispose of disposers.splice(0)) dispose();
      canvas.width = originalSize[0];
      canvas.height = originalSize[1];
    };

    const movePointer = event => {
      if (event.pointerType === 'touch' || reduced || paused) return;
      const rect = canvas.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      pointer.x = event.clientX - rect.left;
      pointer.y = event.clientY - rect.top;
      pointer.inside = pointer.x >= 0 && pointer.x <= rect.width && pointer.y >= 0 && pointer.y <= rect.height;
      pointer.targetX = clamp(pointer.x / rect.width * 2 - 1, -1, 1);
      pointer.targetY = clamp(pointer.y / rect.height * 2 - 1, -1, 1);
    };
    listen(window, 'pointermove', movePointer, { passive: true });
    listen(window, 'pointerout', event => { if (!event.relatedTarget) resetPointer(); }, { passive: true });
    listen(window, 'pointercancel', resetPointer, { passive: true });
    listen(window, 'blur', resetPointer);
    listen(window, 'resize', resize, { passive: true });
    if (window.visualViewport) listen(window.visualViewport, 'resize', resize, { passive: true });
    listen(document, 'visibilitychange', () => {
      resetPointer();
      if (document.hidden) stop();
      else schedule();
    });
    const motionChanged = event => {
      reduced = event.matches;
      if (reduced) {
        elapsed = 0;
        resetPointer();
        resetDisplacement();
      }
      stop();
      schedule();
    };
    if (media?.addEventListener) listen(media, 'change', motionChanged);
    else if (media?.addListener) {
      media.addListener(motionChanged);
      disposers.push(() => media.removeListener(motionChanged));
    }
    if (typeof window.ResizeObserver === 'function') {
      const observer = new window.ResizeObserver(resize);
      observer.observe(canvas);
      disposers.push(() => observer.disconnect());
    }
    if (typeof window.IntersectionObserver === 'function') {
      const observer = new window.IntersectionObserver(entries => {
        intersecting = entries.some(entry => entry.isIntersecting);
        if (!intersecting) stop();
        else schedule();
      });
      observer.observe(canvas);
      disposers.push(() => observer.disconnect());
    } else {
      listen(window, 'scroll', checkViewport, { passive: true });
    }
    if (typeof window.MutationObserver === 'function') {
      const observer = new window.MutationObserver(updateTheme);
      observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
      disposers.push(() => observer.disconnect());
    }

    updateTheme();
    resize();
    if (canDraw()) render(0, false);
    if (reduced) stop();
    else schedule();
    return {
      setPaused(value) {
        if (destroyed) return;
        paused = Boolean(value);
        resetPointer();
        if (paused) stop();
        else schedule();
      },
      destroy: cleanup,
    };
  } catch {
    cleanup();
    return null;
  }
}
