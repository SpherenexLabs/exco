import { useEffect, useRef, useState } from 'react'
import { DrawingUtils, FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision'
import { initializeApp } from 'firebase/app'
import { getDatabase, onValue, ref as dbRef, set } from 'firebase/database'
import { ACTIVITIES, SERVO_MAP, predictActivity, trainModel } from './rfModel'
import './App.css'

const TIP_INDEXES = [4, 8, 12, 16, 20]

const firebaseConfig = {
  apiKey: 'AIzaSyB9ererNsNonAzH0zQo_GS79XPOyCoMxr4',
  authDomain: 'waterdtection.firebaseapp.com',
  databaseURL: 'https://waterdtection-default-rtdb.firebaseio.com',
  projectId: 'waterdtection',
  storageBucket: 'waterdtection.firebasestorage.app',
  messagingSenderId: '690886375729',
  appId: '1:690886375729:web:172c3a47dda6585e4e1810',
  measurementId: 'G-TXF33Y6XY0',
}

const firebaseApp = initializeApp(firebaseConfig)
const database = getDatabase(firebaseApp)

const SENSOR_UNITS = {
  bp: 'mmHg',
  hr: 'bpm',
  hum: '%',
  spo2: '%',
  temp: 'C',
}

function countRaisedFingers(landmarks, handedness = 'Right') {
  if (!landmarks) {
    return 0
  }

  let raised = 0

  // Thumb is mostly horizontal, so x-position works better than y-position.
  const isRightHand = handedness === 'Right'
  const thumbTip = landmarks[TIP_INDEXES[0]]
  const thumbJoint = landmarks[3]
  const thumbIsUp = isRightHand
    ? thumbTip.x < thumbJoint.x
    : thumbTip.x > thumbJoint.x

  if (thumbIsUp) {
    raised += 1
  }

  // Index, middle, ring, pinky are considered up when fingertip is above the PIP joint.
  for (let i = 1; i < TIP_INDEXES.length; i += 1) {
    const tipIndex = TIP_INDEXES[i]
    const tip = landmarks[tipIndex]
    const pip = landmarks[tipIndex - 2]

    if (tip.y < pip.y) {
      raised += 1
    }
  }

  return raised
}

function App() {
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const frameRef = useRef(0)
  const streamRef = useRef(null)
  const stableNumberTimerRef = useRef(null)
  const numberResetTimerRef = useRef(null)
  const lastSentNumberRef = useRef(0)

  const [detectedNumber, setDetectedNumber] = useState(0)
  const [stableDetectedNumber, setStableDetectedNumber] = useState(0)
  const [status, setStatus] = useState('Initializing camera...')
  const [firebaseStatus, setFirebaseStatus] = useState('Connecting to Firebase...')
  const [sensorData, setSensorData] = useState([])
  const [modelReady, setModelReady] = useState(false)
  const [predClassIdx, setPredClassIdx] = useState(0)
  const [predConfidence, setPredConfidence] = useState(0)

  useEffect(() => {
    const excoRef = dbRef(database, 'exco')

    const unsubscribe = onValue(
      excoRef,
      (snapshot) => {
        const values = snapshot.val() ?? {}
        const filteredEntries = Object.entries(values)
          .filter(([key]) => key.toLowerCase() !== 'number')
          .sort(([left], [right]) => left.localeCompare(right))

        setSensorData(filteredEntries)
        setFirebaseStatus('Firebase connected')
      },
      (error) => {
        setFirebaseStatus('Firebase read failed')
        console.error(error)
      },
    )

    return () => {
      unsubscribe()
    }
  }, [])

  useEffect(() => {
    if (stableNumberTimerRef.current) {
      clearTimeout(stableNumberTimerRef.current)
    }

    if (detectedNumber <= 0) {
      setStableDetectedNumber(0)
      return
    }

    // Accept the number only if it stays the same for a short duration.
    stableNumberTimerRef.current = window.setTimeout(() => {
      setStableDetectedNumber(detectedNumber)
    }, 500)
  }, [detectedNumber])

  useEffect(() => {
    if (stableDetectedNumber <= 0) {
      return
    }

    const numberRef = dbRef(database, 'exco/number')

    if (stableDetectedNumber !== lastSentNumberRef.current) {
      set(numberRef, stableDetectedNumber).catch((error) => {
        console.error('Failed to write number to Firebase:', error)
      })
      lastSentNumberRef.current = stableDetectedNumber
    }

    if (numberResetTimerRef.current) {
      clearTimeout(numberResetTimerRef.current)
    }

    numberResetTimerRef.current = window.setTimeout(() => {
      set(numberRef, 0)
        .then(() => {
          lastSentNumberRef.current = 0
        })
        .catch((error) => {
          console.error('Failed to reset Firebase number:', error)
        })
    }, 10_000)
  }, [stableDetectedNumber])

  // Train Random Forest after first render
  useEffect(() => {
    const id = setTimeout(() => {
      trainModel()
      setModelReady(true)
    }, 80)
    return () => clearTimeout(id)
  }, [])

  // Predict activity whenever detected number changes
  useEffect(() => {
    if (!modelReady) return
    const isStable = detectedNumber === stableDetectedNumber && detectedNumber > 0
    const { classIdx, confidence } = predictActivity(detectedNumber, isStable)
    setPredClassIdx(classIdx)
    setPredConfidence(detectedNumber === 0 ? 0 : confidence)
  }, [detectedNumber, stableDetectedNumber, modelReady])

  useEffect(() => {
    let handLandmarker
    let drawingUtils
    let cancelled = false

    const start = async () => {
      try {
        const video = videoRef.current
        const canvas = canvasRef.current

        if (!video || !canvas) {
          return
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            width: { ideal: 960 },
            height: { ideal: 540 },
          },
          audio: false,
        })

        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop())
          return
        }

        streamRef.current = stream
        video.srcObject = stream

        await video.play()

        const vision = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm',
        )

        handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
          },
          runningMode: 'VIDEO',
          numHands: 1,
        })

        if (cancelled) {
          handLandmarker.close()
          return
        }

        drawingUtils = new DrawingUtils(canvas.getContext('2d'))
        // setStatus('Show your hand (1-5) to the camera')

        const render = () => {
          if (cancelled || !handLandmarker) {
            return
          }

          const width = video.videoWidth || 960
          const height = video.videoHeight || 540

          if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width
            canvas.height = height
          }

          const ctx = canvas.getContext('2d')
          ctx.clearRect(0, 0, canvas.width, canvas.height)

          const results = handLandmarker.detectForVideo(video, performance.now())

          if (results.landmarks.length > 0) {
            const landmarks = results.landmarks[0]
            const handLabel = results.handedness[0]?.[0]?.categoryName ?? 'Right'
            const fingerCount = countRaisedFingers(landmarks, handLabel)

            setDetectedNumber(fingerCount)

            drawingUtils.drawConnectors(landmarks, HandLandmarker.HAND_CONNECTIONS, {
              color: '#22d3ee',
              lineWidth: 3,
            })
            drawingUtils.drawLandmarks(landmarks, {
              color: '#487388',
              lineWidth: 2,
              radius: 4,
            })
          } else {
            setDetectedNumber(0)
          }

          frameRef.current = requestAnimationFrame(render)
        }

        render()
      } catch (error) {
        setStatus('Camera permission denied or MediaPipe failed to load.')
        console.error(error)
      }
    }

    start()

    return () => {
      cancelled = true
      cancelAnimationFrame(frameRef.current)

      if (handLandmarker) {
        handLandmarker.close()
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop())
        streamRef.current = null
      }

      if (numberResetTimerRef.current) {
        clearTimeout(numberResetTimerRef.current)
      }

      if (stableNumberTimerRef.current) {
        clearTimeout(stableNumberTimerRef.current)
      }
    }
  }, [])

  const activity = ACTIVITIES[predClassIdx] ?? ACTIVITIES[0]
  const servoAngles = SERVO_MAP[detectedNumber] ?? SERVO_MAP[0]

  return (
    <main className="dashboard">
      <header className="dashboard-header">
        <div className="header-row">
          <div>
            <p className="eyebrow">Realtime Control Surface</p>
            <h1>Wearable Robotic Exoskeleton System</h1>
            <p className="subtitle">{status}</p>
            <p className="header-meta">Node: exco | Stream: Live Telemetry + Vision</p>
          </div>
          <div className="status-stack">
            <p
              className={`chip ${
                firebaseStatus.toLowerCase().includes('connected')
                  ? 'chip-online'
                  : 'chip-offline'
              }`}
            >
              {firebaseStatus}
            </p>
            <p className="chip chip-neutral">Stable Gesture: {stableDetectedNumber}</p>
          </div>
        </div>
      </header>

      <section className="quick-stats" aria-label="Quick stats">
        <article className="stat-card">
          <p className="stat-label">Detected Gesture</p>
          <p className="stat-value">{detectedNumber}</p>
        </article>
        <article className="stat-card">
          <p className="stat-label">Reset Interval</p>
          <p className="stat-value">10s</p>
        </article>
        <article className="stat-card">
          <p className="stat-label">Tracking Hands</p>
          <p className="stat-value">1</p>
        </article>
        <article className="stat-card">
          <p className="stat-label">Firebase Path</p>
          <p className="stat-value stat-small">exco/number</p>
        </article>
      </section>

      <section className="video-card" aria-label="Live hand tracking">
        <div className="video-stage">
          <video
            ref={videoRef}
            className="video-feed"
            autoPlay
            playsInline
            muted
          />
          <canvas ref={canvasRef} className="overlay" />
        </div>

        <div className="result-panel">
          <p className="label">Detected Number</p>
          <p className="number">{detectedNumber}</p>
          {/* <p className="hint">Raise fingers to show numbers from 1 to 5.</p> */}
        </div>
      </section>

      {/* ── ML Activity Prediction ──────────────────────────────────── */}
      <section className="activity-panel" aria-label="ML hand activity prediction">
        <div className="activity-panel-header">
          <div>
            <h2>Hand Activity Prediction</h2>
            <p className="activity-panel-sub">
              Random Forest · 60 Estimators · Features: servo1, servo2, fingerCount
            </p>
          </div>
          <span className={`model-badge ${modelReady ? 'model-ready' : 'model-loading'}`}>
            {modelReady ? '🤖 RF Model Ready' : '⚙️ Training...'}
          </span>
        </div>

        <div className="activity-main-grid">
          {/* Predicted activity */}
          <article className="activity-card" style={{ '--act-accent': activity.accent }}>
            <span className="activity-emoji">{activity.emoji}</span>
            <div>
              <p className="activity-name">{activity.label}</p>
              <p className="activity-desc">{activity.desc}</p>
            </div>
            <div className="confidence-wrap">
              <div className="confidence-track">
                <div
                  className="confidence-fill"
                  style={{ width: `${predConfidence}%` }}
                />
              </div>
              <p className="confidence-label">Confidence {predConfidence}%</p>
            </div>
          </article>

          {/* Servo angle bars */}
          <article className="servo-card">
            <p className="servo-card-title">Servo Angles</p>
            <div className="servo-row">
              <span className="servo-label">Servo 1</span>
              <div className="servo-track">
                <div
                  className="servo-fill s1"
                  style={{ width: `${(servoAngles.s1 / 180) * 100}%` }}
                />
              </div>
              <span className="servo-deg">{servoAngles.s1}&deg;</span>
            </div>
            <div className="servo-row">
              <span className="servo-label">Servo 2</span>
              <div className="servo-track">
                <div
                  className="servo-fill s2"
                  style={{ width: `${(servoAngles.s2 / 180) * 100}%` }}
                />
              </div>
              <span className="servo-deg">{servoAngles.s2}&deg;</span>
            </div>
          </article>

          {/* Activity legend */}
          <div className="activity-legend">
            <p className="legend-title">Activity Map</p>
            {ACTIVITIES.map((act, i) => (
              <div
                key={i}
                className={`legend-row ${predClassIdx === i ? 'legend-active' : ''}`}
                style={{ '--act-accent': act.accent }}
              >
                <span className="legend-emoji">{act.emoji}</span>
                <span className="legend-name">{act.label}</span>
                <span className="legend-servos">
                  {SERVO_MAP[i].s1}&deg;&nbsp;/&nbsp;{SERVO_MAP[i].s2}&deg;
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="sensor-panel" aria-label="Firebase values">
        <h2>Live Sensor Data</h2>
        {sensorData.length === 0 ? (
          <p className="hint">Waiting for values...</p>
        ) : (
          <div className="sensor-grid">
            {sensorData.map(([key, value]) => (
              <article className="sensor-card" key={key}>
                <div className="sensor-top">
                  <p className="sensor-key">{key}</p>
                  <span className="sensor-pill">LIVE</span>
                </div>
                <p className="sensor-value">
                  {String(value)}
                  <span className="sensor-unit">{SENSOR_UNITS[key.toLowerCase()] ?? ''}</span>
                </p>
              </article>
            ))}
          </div>
        )}
      </section>
    </main>
  )
}

export default App
