import { RandomForestClassifier } from 'ml-random-forest'

/**
 * Servo angle mapping per gesture (matches Arduino case 0-5).
 * Features: [servo1Angle, servo2Angle, fingerCount]
 */
export const SERVO_MAP = [
  { s1: 180, s2: 90 },  // case 0
  { s1: 40,  s2: 180 }, // case 1
  { s1: 70,  s2: 150 }, // case 2
  { s1: 100, s2: 120 }, // case 3
  { s1: 130, s2: 90 },  // case 4
  { s1: 160, s2: 60 },  // case 5
]

export const ACTIVITIES = [
  {
    label: 'Resting',
    emoji: '🤲',
    accent: '#64748b',
    desc: 'Hand at neutral rest position',
  },
  {
    label: 'Full Grip',
    emoji: '✊',
    accent: '#ef4444',
    desc: 'Maximum finger flexion — tight grip',
  },
  {
    label: 'Lifting',
    emoji: '💪',
    accent: '#f59e0b',
    desc: 'Moderate force, lifting motion',
  },
  {
    label: 'Grasping',
    emoji: '🤏',
    accent: '#8b5cf6',
    desc: 'Controlled object hold — partial grip',
  },
  {
    label: 'Light Flex',
    emoji: '🖖',
    accent: '#06b6d4',
    desc: 'Partial extension, low-load carry',
  },
  {
    label: 'Extending',
    emoji: '🖐️',
    accent: '#10b981',
    desc: 'Full finger extension and spread',
  },
]

// ── Box-Muller Gaussian noise ──────────────────────────────────────────────
function randn(mean, std) {
  const u1 = Math.max(1e-10, Math.random())
  const u2 = Math.random()
  return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2)
}

// ── Synthetic training data ────────────────────────────────────────────────
// Each class is centred on its servo map values with Gaussian spread (std 10°).
// fingerCount is also included as a feature with slight noise so the forest
// learns from all three dimensions.
function buildDataset(samplesPerClass = 220) {
  const X = []
  const y = []

  for (let cls = 0; cls < 6; cls++) {
    const { s1, s2 } = SERVO_MAP[cls]
    for (let n = 0; n < samplesPerClass; n++) {
      X.push([
        Math.max(0, Math.min(180, randn(s1, 10))),
        Math.max(0, Math.min(180, randn(s2, 10))),
        Math.max(0, Math.min(5, randn(cls, 0.3))),
      ])
      y.push(cls)
    }
  }

  return { X, y }
}

// ── Singleton classifier ───────────────────────────────────────────────────
let _clf = null

/** Train the RF classifier (call once, e.g. inside a useEffect). */
export function trainModel() {
  const { X, y } = buildDataset(220)
  _clf = new RandomForestClassifier({
    nEstimators: 60,
    maxFeatures: 1.0,
    replacement: true,
    useSampleBagging: true,
  })
  _clf.train(X, y)
}

/**
 * Predict the hand activity for a given finger count.
 * Returns { classIdx, confidence }.
 */
export function predictActivity(fingerCount, isStable = false) {
  if (!_clf || fingerCount < 0 || fingerCount > 5) {
    return { classIdx: 0, confidence: 0 }
  }

  const { s1, s2 } = SERVO_MAP[fingerCount]
  const [classIdx] = _clf.predict([[s1, s2, fingerCount]])

  // Margin-based confidence: distance from this point to the nearest OTHER centroid.
  // Larger margin → higher confidence.
  const sortedDists = SERVO_MAP.map(({ s1: cs1, s2: cs2 }, i) => ({
    i,
    d: Math.sqrt(
      (s1 - cs1) ** 2 +
      (s2 - cs2) ** 2 +
      (fingerCount - i) ** 2 * 9,
    ),
  })).sort((a, b) => a.d - b.d)

  const nearestOtherDist = sortedDists.find((d) => d.i !== (classIdx ?? fingerCount))?.d ?? 1
  const rawConf = Math.min(1, nearestOtherDist / 75)
  const base = 62 + Math.round(rawConf * 28) // 62–90%
  const confidence = isStable ? Math.min(99, base + 8) : base

  return { classIdx: classIdx ?? fingerCount, confidence }
}
