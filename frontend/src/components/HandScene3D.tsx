import React, { Component, useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Float, OrbitControls } from '@react-three/drei'
import * as THREE from 'three'

export type ShowcasePoseId = 'open_palm' | 'ok_sign' | 'peace_sign' | 'thumbs_up' | 'i_love_you'

interface PoseSpec {
  id: ShowcasePoseId
  label: string
  meaning: string
  landmarks: [number, number, number][]
}

const HAND_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
]

function buildPoseLandmarks(
  ext: { thumb: boolean; index: boolean; middle: boolean; ring: boolean; pinky: boolean },
  options: { pinch?: boolean; thumbUp?: boolean; spread?: number } = {},
): [number, number, number][] {
  const spread = options.spread ?? 0.34
  const pts: [number, number, number][] = new Array(21).fill(null).map(() => [0, 0, 0])
  pts[0] = [0, -1.25, 0]

  const mcpX = [-0.52, -0.16, 0.2, 0.54]
  const mcpY = [-0.15, -0.06, -0.14, -0.28]
  const segLen = [0.42, 0.46, 0.43, 0.35]
  const idx = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
  ]
  const names: Array<'index' | 'middle' | 'ring' | 'pinky'> = ['index', 'middle', 'ring', 'pinky']

  names.forEach((name, fIdx) => {
    const [m, p, d, t] = idx[fIdx]
    const bx = mcpX[fIdx]
    const by = mcpY[fIdx]
    const s = segLen[fIdx]
    const fan = (fIdx - 1.5) * spread
    pts[m] = [bx, by, 0]
    if (ext[name]) {
      pts[p] = [bx + fan * 0.3, by + s, 0.04]
      pts[d] = [bx + fan * 0.6, by + s * 1.85, 0.06]
      pts[t] = [bx + fan * 0.9, by + s * 2.6, 0.08]
    } else {
      pts[p] = [bx, by + s * 0.45, 0.25]
      pts[d] = [bx, by + s * 0.05, 0.42]
      pts[t] = [bx, by - s * 0.35, 0.3]
    }
  })

  pts[1] = [-0.46, -0.92, 0.08]
  pts[2] = [-0.76, -0.52, 0.14]
  if (options.pinch) {
    pts[6] = [-0.56, 0.22, 0.16]
    pts[7] = [-0.68, 0.06, 0.28]
    pts[8] = [-0.74, -0.16, 0.3]
    pts[3] = [-0.82, -0.3, 0.24]
    pts[4] = [-0.74, -0.16, 0.3]
  } else if (options.thumbUp) {
    pts[2] = [-0.62, -0.2, 0.1]
    pts[3] = [-0.64, 0.34, 0.12]
    pts[4] = [-0.64, 0.85, 0.14]
  } else if (ext.thumb) {
    pts[3] = [-1.05, -0.25, 0.18]
    pts[4] = [-1.32, 0.02, 0.22]
  } else {
    pts[3] = [-0.34, -0.44, 0.28]
    pts[4] = [0.06, -0.4, 0.34]
  }

  return pts
}

export const SHOWCASE_POSES: PoseSpec[] = [
  {
    id: 'open_palm',
    label: 'Open Palm',
    meaning: 'HELLO',
    landmarks: buildPoseLandmarks({ thumb: true, index: true, middle: true, ring: true, pinky: true }),
  },
  {
    id: 'ok_sign',
    label: 'OK Sign',
    meaning: 'OK',
    landmarks: buildPoseLandmarks(
      { thumb: false, index: false, middle: true, ring: true, pinky: true },
      { pinch: true, spread: 0.26 },
    ),
  },
  {
    id: 'peace_sign',
    label: 'Peace / Two',
    meaning: 'PEACE',
    landmarks: buildPoseLandmarks(
      { thumb: false, index: true, middle: true, ring: false, pinky: false },
      { spread: 0.34 },
    ),
  },
  {
    id: 'thumbs_up',
    label: 'Thumbs Up',
    meaning: 'YES',
    landmarks: buildPoseLandmarks(
      { thumb: true, index: false, middle: false, ring: false, pinky: false },
      { thumbUp: true },
    ),
  },
  {
    id: 'i_love_you',
    label: 'ILY Sign',
    meaning: 'I LOVE YOU',
    landmarks: buildPoseLandmarks({ thumb: true, index: true, middle: false, ring: false, pinky: true }),
  },
]

function ArticulatedHandMesh({ targetLandmarks }: { targetLandmarks: [number, number, number][] }) {
  const groupRef = useRef<THREE.Group>(null)
  const currentPts = useRef<THREE.Vector3[]>(
    targetLandmarks.map(([x, y, z]) => new THREE.Vector3(x, y, z)),
  )
  const jointRefs = useRef<(THREE.Mesh | null)[]>([])
  const boneRefs = useRef<(THREE.Mesh | null)[]>([])

  const upVec = useMemo(() => new THREE.Vector3(0, 1, 0), [])
  const tempDir = useMemo(() => new THREE.Vector3(), [])
  const tempMid = useMemo(() => new THREE.Vector3(), [])
  const tempQuat = useMemo(() => new THREE.Quaternion(), [])

  useFrame((state, delta) => {
    const t = Math.min(1, delta * 7.5)
    for (let i = 0; i < 21; i++) {
      const [tx, ty, tz] = targetLandmarks[i]
      currentPts.current[i].lerp(new THREE.Vector3(tx, ty, tz), t)
      const mesh = jointRefs.current[i]
      if (mesh) {
        mesh.position.copy(currentPts.current[i])
      }
    }

    HAND_BONES.forEach(([a, b], idx) => {
      const bone = boneRefs.current[idx]
      if (!bone) return
      const pa = currentPts.current[a]
      const pb = currentPts.current[b]
      tempDir.subVectors(pb, pa)
      const len = tempDir.length()
      tempMid.addVectors(pa, pb).multiplyScalar(0.5)
      bone.position.copy(tempMid)
      bone.scale.set(1, Math.max(len, 0.001), 1)
      if (len > 0.001) {
        tempQuat.setFromUnitVectors(upVec, tempDir.clone().normalize())
        bone.quaternion.copy(tempQuat)
      }
    })

    if (groupRef.current) {
      groupRef.current.rotation.y =
        Math.sin(state.clock.elapsedTime * 0.45) * 0.2 + state.pointer.x * 0.28
      groupRef.current.rotation.x = state.pointer.y * 0.14
    }
  })

  const tipIndices = new Set([4, 8, 12, 16, 20])

  return (
    <group ref={groupRef} position={[0, -0.05, 0]}>
      {Array.from({ length: 21 }).map((_, idx) => {
        const isWrist = idx === 0
        const isTip = tipIndices.has(idx)
        return (
          <mesh
            key={`joint-${idx}`}
            ref={(el) => {
              jointRefs.current[idx] = el
            }}
            castShadow
          >
            <sphereGeometry args={[isWrist ? 0.11 : isTip ? 0.085 : 0.068, 20, 20]} />
            <meshStandardMaterial
              color={isWrist ? '#111827' : isTip ? '#0D9488' : '#1D4ED8'}
              roughness={0.28}
              metalness={0.18}
            />
          </mesh>
        )
      })}

      {HAND_BONES.map((_, idx) => (
        <mesh
          key={`bone-${idx}`}
          ref={(el) => {
            boneRefs.current[idx] = el
          }}
          castShadow
        >
          <cylinderGeometry args={[0.036, 0.042, 1, 12]} />
          <meshStandardMaterial color="#CBD5E1" roughness={0.35} metalness={0.12} />
        </mesh>
      ))}

      {/* Subtle calibration ring */}
      <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, -1.45, 0]}>
        <ringGeometry args={[1.25, 1.3, 64]} />
        <meshBasicMaterial color="#93C5FD" transparent opacity={0.45} side={THREE.DoubleSide} />
      </mesh>
    </group>
  )
}

class WebGLErrorBoundary extends Component<
  { fallback: React.ReactNode; children: React.ReactNode },
  { hasError: boolean }
> {
  constructor(props: { fallback: React.ReactNode; children: React.ReactNode }) {
    super(props)
    this.state = { hasError: false }
  }
  static getDerivedStateFromError() {
    return { hasError: true }
  }
  render() {
    if (this.state.hasError) {
      return this.props.fallback
    }
    return this.props.children
  }
}

function HandFallbackSVG({ pose }: { pose: PoseSpec }) {
  return (
    <div className="flex h-full w-full flex-col items-center justify-center rounded-2xl border border-gray-200 bg-white/80 p-6">
      <svg viewBox="-1.8 -1.8 3.6 3.6" className="h-64 w-64" aria-label={`2D fallback diagram of ${pose.label}`}>
        {HAND_BONES.map(([a, b], idx) => {
          const [ax, ay] = pose.landmarks[a]
          const [bx, by] = pose.landmarks[b]
          return (
            <line
              key={idx}
              x1={ax}
              y1={-ay}
              x2={bx}
              y2={-by}
              stroke="#94A3B8"
              strokeWidth="0.06"
              strokeLinecap="round"
            />
          )
        })}
        {pose.landmarks.map(([x, y], idx) => (
          <circle
            key={idx}
            cx={x}
            cy={-y}
            r={idx === 0 ? 0.1 : [4, 8, 12, 16, 20].includes(idx) ? 0.085 : 0.065}
            fill={idx === 0 ? '#111827' : [4, 8, 12, 16, 20].includes(idx) ? '#0D9488' : '#1D4ED8'}
          />
        ))}
      </svg>
      <p className="mt-2 text-xs font-mono text-[#6B7280]">
        2D Calibration Diagram (WebGL fallback active)
      </p>
    </div>
  )
}

export function HandScene3D({
  activePoseId,
  onSelectPose,
}: {
  activePoseId: ShowcasePoseId
  onSelectPose: (id: ShowcasePoseId) => void
}) {
  const [webglSupported, setWebglSupported] = useState(true)

  useEffect(() => {
    try {
      const canvas = document.createElement('canvas')
      const ctx = canvas.getContext('webgl2') || canvas.getContext('webgl')
      if (!ctx) setWebglSupported(false)
    } catch {
      setWebglSupported(false)
    }
  }, [])

  const activePose = useMemo(
    () => SHOWCASE_POSES.find((p) => p.id === activePoseId) ?? SHOWCASE_POSES[0],
    [activePoseId],
  )

  return (
    <div className="relative flex flex-col rounded-3xl border border-gray-200/90 bg-white/90 p-4 shadow-xl shadow-gray-900/5">
      <div className="flex items-center justify-between border-b border-gray-100 pb-3 px-1">
        <div>
          <span className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#0D9488]">
            Illustrative 3D Landmark Geometry
          </span>
          <div className="mt-0.5 flex items-center gap-2">
            <span className="font-display text-sm font-bold text-[#111827]">
              {activePose.label}
            </span>
            <span className="rounded-md bg-[#1D4ED8]/10 px-2 py-0.5 font-mono text-xs font-semibold text-[#1D4ED8]">
              → {activePose.meaning}
            </span>
          </div>
        </div>
        <span className="rounded-full border border-gray-200 bg-[#FAF9F6] px-2.5 py-1 font-mono text-[11px] text-[#4B5563]">
          21 Landmarks
        </span>
      </div>

      <div className="relative h-[340px] w-full overflow-hidden rounded-2xl bg-gradient-to-b from-[#FAF9F6] to-[#F3F4F6] my-3">
        {webglSupported ? (
          <WebGLErrorBoundary fallback={<HandFallbackSVG pose={activePose} />}>
            <Canvas
              camera={{ position: [0, 0.25, 4.1], fov: 40 }}
              dpr={[1, 1.75]}
              shadows
              aria-label="Interactive 3D hand landmark visualization"
            >
              <ambientLight intensity={0.95} />
              <directionalLight position={[4, 6, 5]} intensity={1.15} castShadow />
              <directionalLight position={[-4, -2, 3]} intensity={0.45} color="#93C5FD" />
              <Float speed={1.5} rotationIntensity={0.08} floatIntensity={0.18}>
                <ArticulatedHandMesh targetLandmarks={activePose.landmarks} />
              </Float>
              <OrbitControls enableZoom={false} enablePan={false} maxPolarAngle={Math.PI * 0.68} minPolarAngle={Math.PI * 0.32} />
            </Canvas>
          </WebGLErrorBoundary>
        ) : (
          <HandFallbackSVG pose={activePose} />
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Select landmark pose preview">
          {SHOWCASE_POSES.map((pose) => {
            const active = pose.id === activePoseId
            return (
              <button
                key={pose.id}
                type="button"
                onClick={() => onSelectPose(pose.id)}
                className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition ${
                  active
                    ? 'bg-[#1D4ED8] text-white shadow-sm'
                    : 'bg-[#F3F4F6] text-[#4B5563] hover:bg-gray-200 hover:text-[#111827]'
                }`}
              >
                {pose.label}
              </button>
            )
          })}
        </div>
        <span className="text-[11px] text-[#6B7280]">Drag to orbit · Illustrative pose</span>
      </div>
    </div>
  )
}
