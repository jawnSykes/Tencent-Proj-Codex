export const DEFAULT_SCENE = {
  version: 1,
  name: 'Garden study',
  output: { width: 1280, height: 720 },
  camera: { height: 3, distance: 8, targetZ: 0, fov: 45, roll: 0 },
  object: { height: 1.9, anchor: [0.5, 0.92], referenceHeight: 0.82, position: [0, 0], speed: 1.8, anchors: [] },
  key: { color: [0.05, 0.8, 0.18], tolerance: 0.22, softness: 0.16, spill: 0.85 },
  shadow: { opacity: 0.72, radius: 0.35, direction: [0.85, -0.5], softness: 0.035 },
  appearance: { exposure: 1, warmth: 0 },
  occlusion: { enabled: true, near: 1, far: 30, softness: 0.06 },
  playback: { duration: 8, loop: false },
  extraction: 'chroma',
  layers: [],
};

export function mergeScene(value = {}) {
  const scene = structuredClone(DEFAULT_SCENE);
  for (const key of Object.keys(scene)) {
    if (Object.hasOwn(value, key)) {
      scene[key] = scene[key] && !Array.isArray(scene[key]) && typeof scene[key] === 'object'
        ? { ...scene[key], ...value[key] } : value[key];
    }
  }
  // Media paths and preparation metadata are carried through for portable manifests.
  scene.media = value.media || {};
  scene.preparation = value.preparation || null;
  return validateScene(scene);
}

const finite = (v, name, low, high) => {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < low || v > high) throw new Error(`${name} must be between ${low} and ${high}.`);
};
const vector = (v, name, n, low, high) => {
  if (!Array.isArray(v) || v.length !== n) throw new Error(`${name} must contain ${n} numbers.`);
  v.forEach((x) => finite(x, name, low, high));
};
export function validateScene(s) {
  if (s.version !== 1) throw new Error('Unsupported scene version. Expected version 1.');
  if (typeof s.name !== 'string') throw new Error('Scene name must be text.');
  finite(s.output.width, 'Output width', 720, 7680); finite(s.output.height, 'Output height', 720, 4320);
  if (!Number.isInteger(s.output.width) || !Number.isInteger(s.output.height)) throw new Error('Output dimensions must be integers.');
  finite(s.camera.height, 'Camera height', 0.1, 100); finite(s.camera.distance, 'Camera distance', 0.5, 1000);
  finite(s.camera.targetZ, 'Camera target', -100, 100); finite(s.camera.fov, 'Field of view', 10, 120);
  finite(s.camera.roll, 'Camera roll', -45, 45);
  if (hasPitch(s.camera)) finite(s.camera.pitch, 'Camera pitch', -45, 89);
  if (s.camera.distance <= s.camera.targetZ) throw new Error('Camera must be behind its ground target.');
  finite(s.object.height, 'Object height', 0.05, 20); finite(s.object.speed, 'Movement speed', 0, 20);
  finite(s.object.referenceHeight, 'Object reference height', 0.01, 1);
  vector(s.object.anchor, 'Object anchor', 2, 0, 1); vector(s.object.position, 'Object position', 2, -1000, 1000);
  vector(s.key.color, 'Key color', 3, 0, 1);
  for (const key of ['tolerance', 'softness', 'spill']) finite(s.key[key], `Key ${key}`, 0, 1);
  finite(s.shadow.opacity, 'Shadow opacity', 0, 1); finite(s.shadow.radius, 'Shadow radius', 0.01, 10);
  vector(s.shadow.direction, 'Shadow ground direction', 2, -4, 4);
  if(Math.abs(s.shadow.direction[1])<.05)throw new Error('Shadow ground direction needs a Z component of at least 0.05.');
  finite(s.shadow.softness, 'Shadow softness', 0, 1);
  finite(s.appearance.exposure, 'Exposure', 0.1, 4); finite(s.appearance.warmth, 'Warmth', -1, 1);
  finite(s.occlusion.near, 'Depth near', 0.01, 1000); finite(s.occlusion.far, 'Depth far', 0.02, 10000);
  if (s.occlusion.far <= s.occlusion.near) throw new Error('Depth far must exceed depth near.');
  finite(s.occlusion.softness, 'Depth softness', 0, 5); finite(s.playback.duration, 'Duration', 0.01, 86400);
  if(typeof s.occlusion.enabled!=='boolean'||typeof s.playback.loop!=='boolean')throw new Error('Occlusion enabled and playback loop must be booleans.');
  if (!['chroma', 'mask', 'alpha'].includes(s.extraction)) throw new Error('Extraction must be chroma, mask, or alpha.');
  if (!Array.isArray(s.object.anchors)) throw new Error('Anchor track must be an array.');
  let previous = -1;
  for (const sample of s.object.anchors) {
    vector(sample, 'Anchor sample [time, u, v]', 3, 0, 86400);
    if (sample[0] <= previous || sample[1] > 1 || sample[2] > 1) throw new Error('Anchor samples need increasing timestamps and normalized coordinates.');
    previous = sample[0];
  }
  if (!Array.isArray(s.layers)) throw new Error('Occlusion layers must be an array.');
  for (const layer of s.layers) {
    finite(layer.depth, 'Layer camera depth', 0.01, 10000);
    if (!Array.isArray(layer.polygon) || layer.polygon.length < 3) throw new Error('Each layer needs at least three polygon vertices.');
    layer.polygon.forEach((p) => vector(p, 'Layer vertex', 2, 0, 1));
  }
  return s;
}

// Pitch from the look-at target, unless an explicit `pitch` (degrees below the horizon; negative looks up)
// is given, plus an optional roll about the optical axis (degrees).
// Positive roll raises the camera's right side, so level ground lines descend toward image right.
// Roll rotates screen offsets only; ray depth along the optical axis is unchanged.
export function cameraBasis(camera) {
  const roll = (camera.roll || 0) * Math.PI / 180;
  const rollBasis = { rollSin: Math.sin(roll), rollCos: Math.cos(roll) };
  if (hasPitch(camera)) {
    const pitch = camera.pitch * Math.PI / 180;
    return { sin: Math.sin(pitch), cos: Math.cos(pitch), ...rollBasis };
  }
  const dz = camera.distance - camera.targetZ;
  const length = Math.hypot(camera.height, dz);
  return { sin: camera.height / length, cos: dz / length, ...rollBasis };
}
const hasPitch = (camera) => camera.pitch !== undefined && camera.pitch !== null;

export function project(point, camera, output) {
  const { sin, cos, rollSin, rollCos } = cameraBasis(camera);
  const rel = [point[0], point[1] - camera.height, point[2] - camera.distance];
  const depth = -sin * rel[1] - cos * rel[2];
  if (depth <= 0.05) return null;
  const focal = output.height / (2 * Math.tan(camera.fov * Math.PI / 360));
  const ux = rel[0] / depth, uy = (cos * rel[1] - sin * rel[2]) / depth;
  return { x: output.width / 2 + focal * (rollCos * ux + rollSin * uy),
    y: output.height / 2 - focal * (rollCos * uy - rollSin * ux), depth };
}

export function unprojectGround(uv, camera, output) {
  const { sin, cos, rollSin, rollCos } = cameraBasis(camera);
  const focal = output.height / (2 * Math.tan(camera.fov * Math.PI / 360));
  const sx = (uv[0] * output.width - output.width / 2) / focal;
  const sy = (output.height / 2 - uv[1] * output.height) / focal;
  const dx = rollCos * sx - rollSin * sy, dy = rollSin * sx + rollCos * sy;
  const ray = [dx, dy * cos - sin, -dy * sin - cos];
  if (ray[1] >= -0.00001) return null;
  const t = -camera.height / ray[1];
  return [ray[0] * t, camera.distance + ray[2] * t];
}

export function move(position, keys, dt, speed, camera) {
  let dx = Number(keys.has('KeyD')) - Number(keys.has('KeyA'));
  let dz = Number(keys.has('KeyS')) - Number(keys.has('KeyW'));
  const length = Math.hypot(dx, dz);
  if (length) { dx /= length; dz /= length; }
  return [Math.max(-50, Math.min(50, position[0] + dx * dt * speed)),
    Math.max(-60, Math.min(camera.distance - 1.25, position[1] + dz * dt * speed))];
}

export function anchorAt(track, time, fallback) {
  if (!track.length) return fallback;
  if (time <= track[0][0]) return track[0].slice(1);
  let lo = 0; let hi = track.length - 1;
  while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (track[mid][0] <= time) lo = mid; else hi = mid - 1; }
  if (lo === track.length - 1) return track[lo].slice(1);
  const a = track[lo]; const b = track[lo + 1]; const t = (time - a[0]) / (b[0] - a[0]);
  return [a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
}

export function localTime(time, duration, loop = false) {
  if (!(duration > 0)) return 0;
  return loop ? ((time % duration) + duration) % duration : Math.min(Math.max(0, time), Math.max(0, duration - 0.001));
}

// Exact integration of a piecewise-constant trajectory, independent of display frame rate.
export function trajectoryAt(time, speed = 1.8) {
  const segments = [
    [0, 1, 0, 0], [1, 2.5, 1, 0], [2.5, 4, -1, 0],
    [4, 5.5, 0, -1], [5.5, 7, 0, 1], [7, 8, 0, 0],
  ];
  const p = [0, 0];
  for (const [start, end, x, z] of segments) {
    const dt = Math.max(0, Math.min(time, end) - start);
    p[0] += dt * speed * x; p[1] += dt * speed * z;
  }
  return p;
}

export class FrameMetrics {
  constructor(limit = 18000) { this.limit = limit; this.reset(); }
  reset() { this.intervals = []; this.cpu = []; this.gpu = []; this.stalls = 0; this.started = null; }
  push(interval, cpu, gpu = null) {
    if (this.started === null) this.started = performance.now();
    if (this.intervals.length >= this.limit) return;
    this.intervals.push(interval); this.cpu.push(cpu);
    if (gpu !== null) this.gpu.push(gpu);
    if (interval > 50) this.stalls++;
  }
  summary() {
    const stats = (values) => {
      if (!values.length) return { mean: 0, p50: 0, p95: 0, p99: 0 };
      const sorted = [...values].sort((a,b) => a-b);
      const percentile = (p) => sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * p) - 1)];
      return { mean: values.reduce((a,b) => a+b,0) / values.length, p50: percentile(0.5), p95: percentile(0.95), p99: percentile(0.99) };
    };
    const intervals = stats(this.intervals);
    return { frames: this.intervals.length, fps: intervals.mean ? 1000 / intervals.mean : 0,
      frameIntervalMs: intervals, cpuSubmitMs: stats(this.cpu), gpuMs: this.gpu.length ? stats(this.gpu) : null,
      stallsOver50ms: this.stalls, sampleLimit: this.limit };
  }
}
