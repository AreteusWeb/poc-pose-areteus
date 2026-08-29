import { useEffect, useRef, useState } from "react";
import type { PoseLandmarker, PoseLandmarkerResult } from "@mediapipe/tasks-vision";
import {
  EXERCISES,
  chainAngle,
  createPoseLandmarker,
  drawSkeleton,
  exerciseFeedback,
  mostVisibleSide,
  type ExerciseId,
} from "./pose.ts";
import "./App.css";

type Status = "idle" | "loading" | "running";

function formatDeg(value: number | null): string {
  return value === null ? "—" : `${Math.round(value)}`;
}

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef(0);
  const lastTimestampRef = useRef(0);
  const lastVideoTimeRef = useRef(-1);
  const fpsFramesRef = useRef(0);
  const fpsWindowStartRef = useRef(0);
  const lastUiUpdateRef = useRef(0);
  const exerciseRef = useRef<ExerciseId>("squat");

  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);
  const [fps, setFps] = useState(0);
  const [exercise, setExercise] = useState<ExerciseId>("squat");
  const [leftAngle, setLeftAngle] = useState<number | null>(null);
  const [rightAngle, setRightAngle] = useState<number | null>(null);
  const [primarySide, setPrimarySide] = useState<"left" | "right" | null>(null);

  useEffect(() => {
    return () => {
      cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach((track) => track.stop());
      landmarkerRef.current?.close();
    };
  }, []);

  function resetAngleState() {
    setLeftAngle(null);
    setRightAngle(null);
    setPrimarySide(null);
  }

  function selectExercise(next: ExerciseId) {
    if (next === exerciseRef.current) return;
    exerciseRef.current = next;
    setExercise(next);
    resetAngleState();
  }

  function stopLoop() {
    cancelAnimationFrame(rafRef.current);
    rafRef.current = 0;
  }

  function detectFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const landmarker = landmarkerRef.current;
    if (!video || !canvas || !landmarker || video.readyState < 2) {
      rafRef.current = requestAnimationFrame(detectFrame);
      return;
    }

    const now = performance.now();
    if (video.currentTime !== lastVideoTimeRef.current && now > lastTimestampRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      lastTimestampRef.current = now;

      let result: PoseLandmarkerResult;
      try {
        result = landmarker.detectForVideo(video, now);
      } catch {
        rafRef.current = requestAnimationFrame(detectFrame);
        return;
      }

      const ctx = canvas.getContext("2d");
      const width = video.videoWidth;
      const height = video.videoHeight;
      if (ctx && width > 0 && height > 0) {
        if (canvas.width !== width) canvas.width = width;
        if (canvas.height !== height) canvas.height = height;

        const landmarks = result.landmarks[0];
        if (landmarks) {
          const { chain } = EXERCISES[exerciseRef.current];
          const left = chainAngle(landmarks, "left", chain);
          const right = chainAngle(landmarks, "right", chain);
          const side = mostVisibleSide(landmarks, chain);

          drawSkeleton(ctx, landmarks, width, height, side, chain);
          if (now - lastUiUpdateRef.current >= 100) {
            lastUiUpdateRef.current = now;
            setLeftAngle(left);
            setRightAngle(right);
            setPrimarySide(side);
          }
        } else {
          ctx.clearRect(0, 0, width, height);
          if (now - lastUiUpdateRef.current >= 100) {
            lastUiUpdateRef.current = now;
            resetAngleState();
          }
        }
      }

      fpsFramesRef.current += 1;
      const elapsed = now - fpsWindowStartRef.current;
      if (elapsed >= 500) {
        setFps((fpsFramesRef.current * 1000) / elapsed);
        fpsFramesRef.current = 0;
        fpsWindowStartRef.current = now;
      }
    }

    rafRef.current = requestAnimationFrame(detectFrame);
  }

  async function start() {
    setError(null);
    setStatus("loading");
    stopLoop();

    try {
      const [stream, landmarker] = await Promise.all([
        navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        }),
        landmarkerRef.current
          ? Promise.resolve(landmarkerRef.current)
          : createPoseLandmarker(),
      ]);

      landmarkerRef.current = landmarker;
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) throw new Error("Video element not found.");
      video.srcObject = stream;
      await video.play();

      lastTimestampRef.current = 0;
      lastVideoTimeRef.current = -1;
      lastUiUpdateRef.current = 0;
      fpsFramesRef.current = 0;
      fpsWindowStartRef.current = performance.now();
      setStatus("running");
      rafRef.current = requestAnimationFrame(detectFrame);
    } catch (err) {
      streamRef.current?.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
      setStatus("idle");
      setError(err instanceof Error ? err.message : "Could not start the camera or pose model.");
    }
  }

  function stop() {
    stopLoop();
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    const canvas = canvasRef.current;
    canvas?.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    setStatus("idle");
    setFps(0);
    resetAngleState();
  }

  const currentExercise = EXERCISES[exercise];
  const primaryAngle = primarySide === "right" ? rightAngle : leftAngle;
  const feedback = exerciseFeedback(primaryAngle, currentExercise);

  return (
    <main className="app">
      <section className="stage-wrap">
        <div className={`stage ${status === "running" ? "mirror" : ""}`}>
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
          {status !== "running" && (
            <div className="placeholder">
              {status === "loading"
                ? "Loading camera and MediaPipe model…"
                : "Press Start to allow camera access and begin pose detection."}
            </div>
          )}
          {status === "running" && feedback.label && (
            <div className={`hud ${feedback.className}`}>
              <p className="hud-label">{feedback.label}</p>
              <p className="hud-angle">
                {formatDeg(primaryAngle)}
                {primaryAngle !== null && <small>°</small>}
              </p>
            </div>
          )}
        </div>
      </section>

      <aside className="panel">
        <div className="card toolbar-card">
          <div className="exercise-toggle" role="group" aria-label="Exercise">
            {Object.values(EXERCISES).map((item) => (
              <button
                key={item.id}
                type="button"
                className={exercise === item.id ? undefined : "secondary"}
                aria-pressed={exercise === item.id}
                onClick={() => selectExercise(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>
          {currentExercise.setupHint && (
            <p className="setup-hint">{currentExercise.setupHint}</p>
          )}
          <div className="toolbar">
            <button type="button" onClick={start} disabled={status === "loading" || status === "running"}>
              Start
            </button>
            <button type="button" className="secondary" onClick={stop} disabled={status !== "running"}>
              Stop
            </button>
          </div>
          {error && <span className="error">{error}</span>}
        </div>

        <div className="card">
          <h2>Detection FPS</h2>
          <div className="metric">
            {status === "running" ? fps.toFixed(0) : "—"}
            <small>fps</small>
          </div>
          <p className="hint">Counts Pose Landmarker inferences, not the monitor refresh rate.</p>
        </div>

        <div className="card">
          <h2>{currentExercise.panelTitle}</h2>
          <div className={`metric squat-metric ${feedback.className}`}>
            {formatDeg(primaryAngle)}
            {primaryAngle !== null && <small>°</small>}
          </div>
          {feedback.label && <p className={`feedback ${feedback.className}`}>{feedback.label}</p>}
          <p className="status">
            {primarySide === "left"
              ? `Using left ${currentExercise.limb} (more visible)`
              : primarySide === "right"
                ? `Using right ${currentExercise.limb} (more visible)`
                : `No pose / ${currentExercise.joint} not visible enough`}
          </p>
          <div className="split">
            <div>
              <h2>Left</h2>
              <div className="metric">
                {formatDeg(leftAngle)}
                {leftAngle !== null && <small>°</small>}
              </div>
            </div>
            <div>
              <h2>Right</h2>
              <div className="metric">
                {formatDeg(rightAngle)}
                {rightAngle !== null && <small>°</small>}
              </div>
            </div>
          </div>
          <p className="hint">{currentExercise.hint}</p>
        </div>
      </aside>
    </main>
  );
}
