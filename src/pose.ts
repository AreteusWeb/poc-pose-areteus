import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

export const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

export const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

export const LEFT_HIP = 23;
export const RIGHT_HIP = 24;
export const LEFT_KNEE = 25;
export const RIGHT_KNEE = 26;
export const LEFT_ANKLE = 27;
export const RIGHT_ANKLE = 28;

const VISIBILITY_MIN = 0.5;

/** Hip–knee–ankle angle at or below this = good squat depth. Tune after real footage. */
export const SQUAT_DEPTH_THRESHOLD_DEG = 100;
/** Above this, treat as standing / not attempting a rep. */
export const SQUAT_STANDING_MIN_DEG = 140;

export type SquatDepthState = "standing" | "descending" | "goodDepth";

export type SquatDepthFeedback = {
  state: SquatDepthState | null;
  label: string;
  className: string;
};

export function squatDepthFeedback(angleDeg: number | null): SquatDepthFeedback {
  if (angleDeg === null) {
    return { state: null, label: "", className: "depth-none" };
  }
  if (angleDeg <= SQUAT_DEPTH_THRESHOLD_DEG) {
    return { state: "goodDepth", label: "Good depth", className: "depth-good" };
  }
  if (angleDeg <= SQUAT_STANDING_MIN_DEG) {
    return { state: "descending", label: "Go deeper", className: "depth-shallow" };
  }
  return { state: "standing", label: "Stand tall", className: "depth-standing" };
}

export async function createPoseLandmarker(): Promise<PoseLandmarker> {
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);
  const shared = {
    runningMode: "VIDEO" as const,
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };

  try {
    return await PoseLandmarker.createFromOptions(vision, {
      ...shared,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    });
  } catch {
    return await PoseLandmarker.createFromOptions(vision, {
      ...shared,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
    });
  }
}

/** Angle at `mid` formed by points `a`–`mid`–`c`, in degrees (0–180). */
export function jointAngleDeg(
  a: NormalizedLandmark,
  mid: NormalizedLandmark,
  c: NormalizedLandmark,
): number {
  const abx = a.x - mid.x;
  const aby = a.y - mid.y;
  const cbx = c.x - mid.x;
  const cby = c.y - mid.y;
  const magAB = Math.hypot(abx, aby);
  const magCB = Math.hypot(cbx, cby);
  if (magAB < 1e-6 || magCB < 1e-6) return Number.NaN;
  const cos = Math.min(1, Math.max(-1, (abx * cbx + aby * cby) / (magAB * magCB)));
  return (Math.acos(cos) * 180) / Math.PI;
}

export function isVisible(lm: NormalizedLandmark | undefined): lm is NormalizedLandmark {
  return lm !== undefined && (lm.visibility ?? 1) >= VISIBILITY_MIN;
}

export function kneeAngle(
  landmarks: NormalizedLandmark[],
  side: "left" | "right",
): number | null {
  const hip = landmarks[side === "left" ? LEFT_HIP : RIGHT_HIP];
  const knee = landmarks[side === "left" ? LEFT_KNEE : RIGHT_KNEE];
  const ankle = landmarks[side === "left" ? LEFT_ANKLE : RIGHT_ANKLE];
  if (!isVisible(hip) || !isVisible(knee) || !isVisible(ankle)) return null;
  const angle = jointAngleDeg(hip, knee, ankle);
  return Number.isFinite(angle) ? angle : null;
}

export function sideVisibility(
  landmarks: NormalizedLandmark[],
  side: "left" | "right",
): number {
  const hip = landmarks[side === "left" ? LEFT_HIP : RIGHT_HIP];
  const knee = landmarks[side === "left" ? LEFT_KNEE : RIGHT_KNEE];
  const ankle = landmarks[side === "left" ? LEFT_ANKLE : RIGHT_ANKLE];
  return Math.min(hip?.visibility ?? 0, knee?.visibility ?? 0, ankle?.visibility ?? 0);
}

export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
  highlightSide: "left" | "right" | null,
): void {
  ctx.clearRect(0, 0, width, height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  ctx.strokeStyle = "rgba(124, 255, 178, 0.85)";
  ctx.lineWidth = 3;
  for (const conn of PoseLandmarker.POSE_CONNECTIONS) {
    const a = landmarks[conn.start];
    const b = landmarks[conn.end];
    if (!isVisible(a) || !isVisible(b)) continue;
    ctx.beginPath();
    ctx.moveTo(a.x * width, a.y * height);
    ctx.lineTo(b.x * width, b.y * height);
    ctx.stroke();
  }

  if (highlightSide) {
    const chain =
      highlightSide === "left"
        ? [LEFT_HIP, LEFT_KNEE, LEFT_ANKLE]
        : [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE];
    ctx.strokeStyle = "#ffe566";
    ctx.lineWidth = 5;
    for (let i = 0; i < chain.length - 1; i += 1) {
      const a = landmarks[chain[i]];
      const b = landmarks[chain[i + 1]];
      if (!isVisible(a) || !isVisible(b)) continue;
      ctx.beginPath();
      ctx.moveTo(a.x * width, a.y * height);
      ctx.lineTo(b.x * width, b.y * height);
      ctx.stroke();
    }
  }

  for (const lm of landmarks) {
    if (!isVisible(lm)) continue;
    ctx.fillStyle = "#f5f7fa";
    ctx.beginPath();
    ctx.arc(lm.x * width, lm.y * height, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  if (highlightSide) {
    const knee = landmarks[highlightSide === "left" ? LEFT_KNEE : RIGHT_KNEE];
    if (isVisible(knee)) {
      ctx.fillStyle = "#ffe566";
      ctx.beginPath();
      ctx.arc(knee.x * width, knee.y * height, 7, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
