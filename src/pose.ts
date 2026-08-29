import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

export const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

export const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";

export const LEFT_SHOULDER = 11;
export const RIGHT_SHOULDER = 12;
export const LEFT_ELBOW = 13;
export const RIGHT_ELBOW = 14;
export const LEFT_WRIST = 15;
export const RIGHT_WRIST = 16;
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

/** Elbow angle at or below this = full bicep contraction. Tune after real footage. */
export const BICEP_CURL_CONTRACTION_THRESHOLD_DEG = 55;
/** Above this, treat as arm extended / not attempting a curl. */
export const BICEP_CURL_EXTENDED_MIN_DEG = 140;

/** Elbow angle at or below this = good push-up depth. Tune after real footage. */
export const PUSHUP_DEPTH_THRESHOLD_DEG = 90;
/** Above this, treat as arms extended / top of the rep. */
export const PUSHUP_EXTENDED_MIN_DEG = 140;

export type ExerciseId = "squat" | "bicepCurl" | "pushup";
export type Side = "left" | "right";
export type LandmarkTriple = readonly [number, number, number];

export type ExerciseConfig = {
  id: ExerciseId;
  label: string;
  panelTitle: string;
  limb: string;
  joint: string;
  chain: { left: LandmarkTriple; right: LandmarkTriple };
  successThresholdDeg: number;
  startMinDeg: number;
  labels: { start: string; inProgress: string; success: string };
  hint: string;
  setupHint?: string;
};

const ARM_CHAIN = {
  left: [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST],
  right: [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST],
} as const satisfies ExerciseConfig["chain"];

export const EXERCISES: Record<ExerciseId, ExerciseConfig> = {
  squat: {
    id: "squat",
    label: "Squat",
    panelTitle: "Knee angle · squat",
    limb: "leg",
    joint: "knee",
    chain: {
      left: [LEFT_HIP, LEFT_KNEE, LEFT_ANKLE],
      right: [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE],
    },
    successThresholdDeg: SQUAT_DEPTH_THRESHOLD_DEG,
    startMinDeg: SQUAT_STANDING_MIN_DEG,
    labels: {
      start: "Stand tall",
      inProgress: "Go deeper",
      success: "Good depth",
    },
    hint:
      "Color is a depth threshold only, not full form. Standing is usually ~170–180°. At the bottom of a squat, ~70–90°. Film from the side: a front view flattens the 2D angle so it will not match real knee flexion. The hip–knee–ankle chain is highlighted in yellow.",
  },
  bicepCurl: {
    id: "bicepCurl",
    label: "Bicep Curl",
    panelTitle: "Elbow angle · bicep curl",
    limb: "arm",
    joint: "elbow",
    chain: ARM_CHAIN,
    successThresholdDeg: BICEP_CURL_CONTRACTION_THRESHOLD_DEG,
    startMinDeg: BICEP_CURL_EXTENDED_MIN_DEG,
    labels: {
      start: "Arm extended",
      inProgress: "Curl up",
      success: "Full contraction",
    },
    hint:
      "Color is a contraction threshold only, not full form. An extended arm is usually ~170–180°. A full curl is typically ~30–60°. Film from the side: a front view flattens the 2D angle so it will not match real elbow flexion. The shoulder–elbow–wrist chain is highlighted in yellow.",
  },
  pushup: {
    id: "pushup",
    label: "Push-up",
    panelTitle: "Elbow angle · push-up",
    limb: "arm",
    joint: "elbow",
    chain: ARM_CHAIN,
    successThresholdDeg: PUSHUP_DEPTH_THRESHOLD_DEG,
    startMinDeg: PUSHUP_EXTENDED_MIN_DEG,
    labels: {
      start: "Arms extended",
      inProgress: "Lower down",
      success: "Good depth",
    },
    hint:
      "Color is a depth threshold only, not full form. Arms locked out at the top are usually ~170–180°. A solid bottom position is typically ~70–90°. Film from the side at floor level: a front or high view flattens the 2D angle so it will not match real elbow flexion. The shoulder–elbow–wrist chain is highlighted in yellow.",
    setupHint: "Position camera to your side, at floor level",
  },
};

export type AngleFeedbackState = "start" | "inProgress" | "success";

export type AngleFeedback = {
  state: AngleFeedbackState | null;
  label: string;
  className: string;
};

export function exerciseFeedback(
  angleDeg: number | null,
  exercise: ExerciseConfig,
): AngleFeedback {
  if (angleDeg === null) {
    return { state: null, label: "", className: "depth-none" };
  }
  if (angleDeg <= exercise.successThresholdDeg) {
    return { state: "success", label: exercise.labels.success, className: "depth-good" };
  }
  if (angleDeg <= exercise.startMinDeg) {
    return { state: "inProgress", label: exercise.labels.inProgress, className: "depth-shallow" };
  }
  return { state: "start", label: exercise.labels.start, className: "depth-standing" };
}

export function squatDepthFeedback(angleDeg: number | null): AngleFeedback {
  return exerciseFeedback(angleDeg, EXERCISES.squat);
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

export function chainAngle(
  landmarks: NormalizedLandmark[],
  side: Side,
  chain: ExerciseConfig["chain"],
): number | null {
  const [proximal, mid, distal] = chain[side];
  const a = landmarks[proximal];
  const b = landmarks[mid];
  const c = landmarks[distal];
  if (!isVisible(a) || !isVisible(b) || !isVisible(c)) return null;
  const angle = jointAngleDeg(a, b, c);
  return Number.isFinite(angle) ? angle : null;
}

export function kneeAngle(
  landmarks: NormalizedLandmark[],
  side: Side,
): number | null {
  return chainAngle(landmarks, side, EXERCISES.squat.chain);
}

export function sideVisibility(
  landmarks: NormalizedLandmark[],
  side: Side,
  chain: ExerciseConfig["chain"],
): number {
  const [proximal, mid, distal] = chain[side];
  return Math.min(
    landmarks[proximal]?.visibility ?? 0,
    landmarks[mid]?.visibility ?? 0,
    landmarks[distal]?.visibility ?? 0,
  );
}

export function mostVisibleSide(
  landmarks: NormalizedLandmark[],
  chain: ExerciseConfig["chain"],
): Side | null {
  const leftVis = sideVisibility(landmarks, "left", chain);
  const rightVis = sideVisibility(landmarks, "right", chain);
  if (leftVis < VISIBILITY_MIN && rightVis < VISIBILITY_MIN) return null;
  return leftVis >= rightVis ? "left" : "right";
}

export function drawSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: NormalizedLandmark[],
  width: number,
  height: number,
  highlightSide: Side | null,
  highlightChain: ExerciseConfig["chain"] = EXERCISES.squat.chain,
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
    const chain = highlightChain[highlightSide];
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
    const midIndex = highlightChain[highlightSide][1];
    const mid = landmarks[midIndex];
    if (isVisible(mid)) {
      ctx.fillStyle = "#ffe566";
      ctx.beginPath();
      ctx.arc(mid.x * width, mid.y * height, 7, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
