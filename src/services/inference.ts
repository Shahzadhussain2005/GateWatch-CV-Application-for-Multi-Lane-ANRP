/**
 * Client for the GateWatch FastAPI inference backend.
 * Models: models/best.pt (vehicle) + models/number-plate-yolo26s.pt (ANPR) + OCR.
 */

import type { VehicleClass, VehiclePassage } from '../types'

const API_BASE = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000'

export interface FrameInput {
  data: Blob | File
  lane: number
  capturedAt?: string
}

export interface ClassificationResult {
  vehicleClass: VehicleClass | string
  confidence: number
  rawLabel?: string
  bbox?: number[]
}

export interface PlateResult {
  plate: string
  confidence: number
  ocrConfidence?: number
  bbox?: number[]
}

export interface InferResponse {
  result: {
    lane: number
    vehicle: ClassificationResult | null
    plate: PlateResult | null
    vehicles: ClassificationResult[]
    plates: PlateResult[]
    imageSize: { width: number; height: number }
  }
  passage: VehiclePassage | null
  recordedAt: string
}

export interface ModelStatus {
  vehicle_loaded: boolean
  plate_loaded: boolean
  ocr_loaded: boolean
  vehicle_path: string | null
  plate_path: string | null
  vehicle_classes: string[]
  error: string | null
}

export async function getModelStatus(): Promise<ModelStatus> {
  const res = await fetch(`${API_BASE}/models/status`)
  if (!res.ok) throw new Error(`Status ${res.status}`)
  return res.json()
}

export async function getLivePassages(): Promise<VehiclePassage[]> {
  const res = await fetch(`${API_BASE}/passages/live`)
  if (!res.ok) throw new Error(`Status ${res.status}`)
  const data = await res.json()
  return data.passages ?? []
}

export async function runInference(
  file: Blob | File,
  lane: number,
  record = true,
): Promise<InferResponse> {
  const body = new FormData()
  body.append('file', file, file instanceof File ? file.name : 'frame.jpg')
  body.append('lane', String(lane))
  body.append('record', String(record))
  const res = await fetch(`${API_BASE}/infer`, { method: 'POST', body })
  if (!res.ok) {
    const detail = await res.text()
    throw new Error(detail || `Infer failed (${res.status})`)
  }
  return res.json()
}

export async function classifyVehicle(
  frame: FrameInput,
): Promise<ClassificationResult> {
  const out = await runInference(frame.data, frame.lane, false)
  if (!out.result.vehicle) throw new Error('No vehicle detected')
  return out.result.vehicle
}

export async function extractPlate(frame: FrameInput): Promise<PlateResult> {
  const out = await runInference(frame.data, frame.lane, false)
  if (!out.result.plate) throw new Error('No plate detected')
  return out.result.plate
}

export async function matchPassage(
  _plate: string,
  _lane: number,
): Promise<{ enteredAt: string; exitedAt: string | null } | null> {
  return null
}

export { API_BASE }
