import { Canvas, useFrame } from '@react-three/fiber'
import { useMemo, useRef, useState } from 'react'
import * as THREE from 'three'

/**
 * A three-dimensional rendering of the 21-landmark hand graph.
 *
 * This is not a decorative object: the node count, the index ordering and the
 * edge list below are exactly the topology MediaPipe returns and exactly what
 * the recognition pipeline consumes. Fingertips (indices 4, 8, 12, 16, 20) are
 * highlighted because those five landmarks carry most of the discriminative
 * signal for fingerspelling handshapes.
 *
 * The pose is a stylised reference pose, not a live reconstruction — the page
 * says so, and no prediction is implied by it.
 */

import { EDGES, FINGERTIPS as TIPS, LANDMARKS } from '../lib/handLandmarks'

const VERTICES: [number, number, number][] = LANDMARKS.map(([x, y, z]) => [x, y, z])

const FOREST = '#1F4B43'
const SIGNAL = '#D9542B'
const PALE = '#8FA9A2'

function HandGraph({ pointer, scrollRef }: { pointer: React.MutableRefObject<{ x: number; y: number }>; scrollRef: React.MutableRefObject<number> }) {
  const group = useRef<THREE.Group>(null!)
  const [hovered, setHovered] = useState(false)

  const sphere = useMemo(() => new THREE.SphereGeometry(0.035, 20, 20), [])
  const tipSphere = useMemo(() => new THREE.SphereGeometry(0.052, 24, 24), [])
  const nodeMaterial = useMemo(() => new THREE.MeshStandardMaterial({ color: FOREST, roughness: 0.35, metalness: 0.1 }), [])
  const tipMaterial = useMemo(() => new THREE.MeshStandardMaterial({ color: SIGNAL, roughness: 0.3, metalness: 0.05 }), [])
  const lineGeometry = useMemo(() => {
    const positions = new Float32Array(EDGES.length * 6)
    EDGES.forEach(([a, b], i) => {
      positions.set(LANDMARKS[a], i * 6)
      positions.set(LANDMARKS[b], i * 6 + 3)
    })
    const geo = new THREE.BufferGeometry()
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    return geo
  }, [])

  useFrame((state, delta) => {
    if (!group.current) return
    const t = state.clock.elapsedTime
    // Idle drift is deliberately slow: the object should feel observed, not busy.
    const targetY = pointer.current.x * 0.34 + Math.sin(t * 0.22) * 0.06
    const targetX = pointer.current.y * 0.2 - scrollRef.current * 0.35
    group.current.rotation.y += (targetY - group.current.rotation.y) * Math.min(1, delta * 2.4)
    group.current.rotation.x += (targetX - group.current.rotation.x) * Math.min(1, delta * 2.4)
    group.current.position.y = Math.sin(t * 0.6) * 0.035 - scrollRef.current * 0.15
    const s = hovered ? 1.03 : 1
    group.current.scale.lerp(new THREE.Vector3(s, s, s), Math.min(1, delta * 3))
  })

  return (
    <group
      ref={group}
      onPointerOver={() => setHovered(true)}
      onPointerOut={() => setHovered(false)}
      position={[0, 0, 0]}
    >
      <lineSegments geometry={lineGeometry}>
        <lineBasicMaterial color={PALE} transparent opacity={0.85} />
      </lineSegments>

      {VERTICES.map((position, index) => (
        <mesh
          key={index}
          geometry={TIPS.has(index) ? tipSphere : sphere}
          material={TIPS.has(index) ? tipMaterial : nodeMaterial}
          position={position}
        />
      ))}
    </group>
  )
}

function Halo() {
  const mesh = useRef<THREE.Mesh>(null!)
  useFrame((state) => {
    if (!mesh.current) return
    const pulse = 1 + Math.sin(state.clock.elapsedTime * 0.5) * 0.015
    mesh.current.scale.setScalar(pulse)
  })
  return (
    <mesh ref={mesh} position={[0, 0, -1.2]}>
      <circleGeometry args={[1.85, 64]} />
      <meshBasicMaterial color="#E7E1D6" transparent opacity={0.55} />
    </mesh>
  )
}

export interface HandField3DProps {
  className?: string
  /** Live 0..1 page progress. A ref, not a value, so scroll does not force a
   *  React re-render on every wheel event — the frame loop reads it directly. */
  scrollRef?: React.MutableRefObject<number>
}

export default function HandField3D({ className, scrollRef }: HandField3DProps) {
  const pointer = useRef({ x: 0, y: 0 })
  const localScroll = useRef(0)
  const progressRef = scrollRef ?? localScroll

  return (
    <div
      className={className}
      onPointerMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect()
        pointer.current.x = ((event.clientX - rect.left) / rect.width - 0.5) * 2
        pointer.current.y = ((event.clientY - rect.top) / rect.height - 0.5) * 2
      }}
      onPointerLeave={() => {
        pointer.current.x = 0
        pointer.current.y = 0
      }}
      aria-hidden="true"
    >
      <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [0, 0, 3.1], fov: 42 }}
        gl={{ antialias: true, alpha: true, powerPreference: 'low-power' }}
      >
        <ambientLight intensity={0.85} />
        <directionalLight position={[3, 4, 5]} intensity={1.15} color="#FFFFFF" />
        <directionalLight position={[-4, -2, 2]} intensity={0.4} color="#D8E7E2" />
        <Halo />
        <HandGraph pointer={pointer} scrollRef={progressRef} />
      </Canvas>
    </div>
  )
}
