/**
 * The 21-point hand topology, shared by the 3D hero and its 2D fallback.
 *
 * Index order and edge list match MediaPipe's `HAND_CONNECTIONS`, which is what
 * the recognition pipeline actually produces. Kept dependency-free so the
 * fallback renderer never pulls three.js into the bundle.
 */

export const LANDMARKS: ReadonlyArray<readonly [number, number, number]> = [
  [0.0, -1.0, 0.0],
  [-0.3, -0.78, 0.06],
  [-0.52, -0.56, 0.12],
  [-0.66, -0.36, 0.16],
  [-0.76, -0.18, 0.18],
  [-0.34, -0.12, 0.0],
  [-0.38, 0.28, 0.02],
  [-0.4, 0.56, 0.03],
  [-0.41, 0.8, 0.03],
  [-0.1, -0.16, 0.0],
  [-0.11, 0.32, 0.02],
  [-0.11, 0.64, 0.02],
  [-0.11, 0.92, 0.02],
  [0.13, -0.14, 0.0],
  [0.15, 0.28, 0.02],
  [0.16, 0.58, 0.02],
  [0.17, 0.83, 0.02],
  [0.34, -0.06, 0.0],
  [0.4, 0.24, 0.02],
  [0.43, 0.48, 0.02],
  [0.45, 0.68, 0.02],
]

export const EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
]

export const FINGERTIPS: ReadonlySet<number> = new Set([4, 8, 12, 16, 20])

export const FINGER_NAMES = ['thumb', 'index', 'middle', 'ring', 'little'] as const

/** Project into a 0..100 viewBox with a small margin, for the SVG fallback. */
export function project2D([x, y]: readonly [number, number, number], size = 100, margin = 12): [number, number] {
  const span = size - margin * 2
  return [margin + ((x + 1) / 2) * span, margin + ((y + 1) / 2) * span]
}
