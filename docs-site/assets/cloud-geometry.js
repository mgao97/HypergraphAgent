/** Hypergraph backdrop geometry: nodes + multi-node hyperedges. */
const TAU = Math.PI * 2;
const fraction = value => value - Math.floor(value);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function hash(i, salt = 0) {
  return fraction(Math.sin((i + 1) * 12.9898 + salt * 78.233) * 43758.5453);
}

/**
 * Build a soft clustered hypergraph in unit-ish coordinates.
 * @returns {{nodes: {x:number,y:number,z:number,weight:number}[], hyperedges: {members:number[], tone:number}[]}}
 */
export function sampleHypergraph({ nodeCount = 220, edgeCount = 38 } = {}) {
  const n = clamp(Math.floor(nodeCount), 40, 400);
  const m = clamp(Math.floor(edgeCount), 8, 80);
  const clusterCount = 7;
  const centers = Array.from({ length: clusterCount }, (_, c) => {
    const a = (c / clusterCount) * TAU + 0.35;
    const r = 0.42 + 0.12 * hash(c, 1);
    return {
      x: Math.cos(a) * r,
      y: Math.sin(a) * r * 0.72,
      z: (hash(c, 2) - 0.5) * 0.55,
    };
  });

  const nodes = Array.from({ length: n }, (_, i) => {
    const cluster = Math.floor(hash(i, 3) * clusterCount) % clusterCount;
    const center = centers[cluster];
    const spread = 0.12 + 0.1 * hash(i, 4);
    const a = hash(i, 5) * TAU;
    const rr = Math.pow(hash(i, 6), 0.55) * spread;
    const x = center.x + Math.cos(a) * rr + (hash(i, 7) - 0.5) * 0.04;
    const y = center.y + Math.sin(a) * rr * 0.9 + (hash(i, 8) - 0.5) * 0.03;
    const z = center.z + (hash(i, 9) - 0.5) * 0.18;
    return {
      x: x * 1.15,
      y: y * 1.05,
      z,
      weight: 0.4 + 0.6 * hash(i, 10),
      cluster,
    };
  });

  const hyperedges = [];
  for (let e = 0; e < m; e += 1) {
    const preferCluster = Math.floor(hash(e, 11) * clusterCount) % clusterCount;
    const pool = nodes
      .map((node, index) => ({ index, node, score: (node.cluster === preferCluster ? 0 : 1) + hash(e * 17 + index, 12) }))
      .sort((a, b) => a.score - b.score);
    const size = 3 + Math.floor(hash(e, 13) * 5); // 3..7
    const members = pool.slice(0, size).map(item => item.index);
    // Occasional cross-cluster hyperedge for higher-order feel.
    if (hash(e, 14) > 0.72) {
      const other = Math.floor(hash(e, 15) * n) % n;
      if (!members.includes(other)) members.push(other);
    }
    hyperedges.push({
      members,
      tone: e % 3,
    });
  }

  return { nodes, hyperedges };
}

/** @deprecated kept for any leftover imports; prefer sampleHypergraph */
export function sampleCloud(count = 6000) {
  const { nodes } = sampleHypergraph({ nodeCount: Math.min(400, Math.max(80, Math.floor(count / 20))) });
  return nodes;
}

/** Project a 3D point to screen. Depth is 0 far … 1 near. */
export function projectCloudPoint(point, width, height, angles = { pitch: 0.18, yaw: 0.1, roll: -0.06 }) {
  const { pitch, yaw, roll } = angles;
  const y1 = point.y * Math.cos(pitch) - point.z * Math.sin(pitch);
  const z1 = point.y * Math.sin(pitch) + point.z * Math.cos(pitch);
  const x2 = point.x * Math.cos(yaw) + z1 * Math.sin(yaw);
  const z2 = -point.x * Math.sin(yaw) + z1 * Math.cos(yaw);
  const x3 = x2 * Math.cos(roll) - y1 * Math.sin(roll);
  const y3 = x2 * Math.sin(roll) + y1 * Math.cos(roll);
  const perspective = 4.6 / (4.6 - z2);
  return {
    x: width * 0.5 + x3 * width * 0.36 * perspective,
    y: height * 0.52 + y3 * height * 0.38 * perspective,
    depth: clamp((z2 + 1.2) / 2.4, 0, 1),
    perspective,
  };
}

/** Convex hull of 2D points (Andrew's monotone chain). */
export function convexHull(points) {
  const pts = points
    .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y))
    .sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
  if (pts.length <= 2) return pts.slice();
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = pts.length - 1; i >= 0; i -= 1) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}
