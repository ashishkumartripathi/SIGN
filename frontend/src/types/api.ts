export type RecognitionMode = 'landmark_core' | 'landmark_ml' | 'asl_cnn'

export type RecognitionStatus =
  | 'camera_off'
  | 'no_hand'
  | 'hand_detected'
  | 'recognized'
  | 'uncertain'
  | 'unsupported'
  | 'error'

export interface LandmarkPoint {
  x: number
  y: number
  z: number
}

export interface TopCandidate {
  gesture_id: string
  display_name: string
  meaning: string
  probability: number
  score?: number
}

export interface PredictionResponse {
  status: Exclude<RecognitionStatus, 'camera_off' | 'hand_detected' | 'error'>
  mode: RecognitionMode
  hand_detected: boolean
  hand_count: number
  handedness: string | null
  edge_clipped: boolean
  gesture_id: string | null
  display_name: string | null
  meaning: string | null
  text_token: string | null
  action: 'append_word' | 'append_char' | 'space' | 'delete' | null
  confidence: number
  margin: number
  rejection_reason: string | null
  mapped_from_artifact?: string | null
  top_candidates: TopCandidate[]
  landmarks: LandmarkPoint[]
  connections: [number, number][]
  bbox: {
    x_min: number
    y_min: number
    x_max: number
    y_max: number
  } | null
  finger_states: Record<string, string>
  model_version: string
  latency_ms: number
}

export interface GestureDefinition {
  gesture_id: string
  display_name: string
  meaning: string
  text_token: string
  action: string
  mode: string
  hand_configuration: string
  training_sample_count: string
  model_support: string
  limitations: string
}

export interface HealthResponse {
  status: 'ok' | 'degraded'
  hand_detector_ready: boolean
  hand_detector_backend: string
  hand_detector_error: string | null
  modes: Record<
    RecognitionMode,
    {
      available: boolean
      version: string
    }
  >
}

export interface DatasetSummary {
  dataset_id: string
  path_exists: boolean
  total_samples: number
  class_counts: Record<string, number>
  subject_count: number
  recent_samples: {
    sample_id: string
    label: string
    subject_id: string
    handedness: string | null
    created_at: string
  }[]
}

export interface ModelRecord {
  version: string
  model_family: string
  created_at: string
  dataset_version: string
  classes: string[]
  metrics: Record<string, unknown>
  training_config: Record<string, unknown>
  artifact_path: string
  sha256: string
  validated: boolean
  status: string
}

export interface ModelRegistryResponse {
  active: Record<string, string | null>
  history: {
    model_family: string
    from_version: string | null
    to_version: string
    timestamp: string
    action: string
  }[]
  models: ModelRecord[]
}
