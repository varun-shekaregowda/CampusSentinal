# Campus Sentinel

**Campus Sentinel: Multi-Camera Edge AI Surveillance, Academic Integrity & Energy Wastage Monitoring Platform**

Campus Sentinel is a local, multi-camera Edge AI surveillance platform built for institutional campuses. Each configured camera stream runs in an isolated OS process (`multiprocessing.Process`) paired with a FastAPI/Uvicorn backend and an obsidian command-center web dashboard, delivering low-latency MJPEG video, live WebSocket alerts, SQLite incident persistence, and browser-playable H.264/WebM forensic evidence clips without external cloud dependencies.

---

## Modules Overview

1. **Exam Malpractice Detection (`EXAM`, `EXAM_FRONT`, `EXAM_REAR`)**
   - Uses single-pass `yolov8n-pose.pt` + ByteTrack with frame-border (`45 px` margin) and shoulder-confidence (`>= 0.50`, width `>= 28 px`) guards.
   - Learns a per-student neutral nose-to-shoulder baseline over 15 warmup frames (with slow EMA adaptation `alpha = 0.015` when unflagged) to compensate for wide-angle lens perspective.
   - Detects sustained **Lateral Head Turns**, **180° Backward Turns**, and **Cross-Desk Arm Reaches** (`> 1.35 * shoulder_width`) using a `1.8 s` trigger window and `0.25 s` flicker grace window.
   - Renders **suspect-only** overlays (`35%–99%` Amber `SUSPICION`, `100%` Red locked `MALPRACTICE DETECTED`) and excludes one patrolling invigilator via a perspective-aware Single-Invigilator Roaming Tracker.

2. **Restricted Perimeter Security (`SECURITY`)**
   - Gates `yolov8n.pt` + ByteTrack inference through `MotionGator` (MOG2 background subtraction with morphological filtering and a 25-frame heartbeat failsafe).
   - Validates human bounding geometry, performs polygon ROI footpoint testing (`cv2.pointPolygonTest`), computes directional entry vectors, escalates dwells exceeding `3.0 s` from `INTRUSION` to `LOITERING`, and enforces a `5.0 s` per-track debounce.

3. **Alert-Only Classroom Energy Wastage Monitoring (`ENERGY`)**
   - Evaluates room occupancy via `MotionGator`-gated `yolov8n.pt`, ambient brightness (`>= 65.0 Lux`), and upper-35% ceiling-fan rotation frame differencing.
   - After a `5.0 s` unoccupied grace timer, raises `ENERGY WASTAGE` alerts and continuously integrates wasted `Wh` and `kWh` using calibrated classroom loads (`80 W` lighting, `75 W` ceiling fan) with zero physical relay wiring required.

---

## Project Structure

```text
CampusSentinal/
├── run.py                          # FastAPI/Uvicorn server, worker process lifecycle, REST & WS APIs
├── requirements.txt                # Python runtime dependencies
├── .gitignore                      # Git ignore rules for caches, venvs, temp clips, and LaTeX build files
├── README.md                       # Project documentation and quick-start guide
├── core/
│   ├── __init__.py                 # Core package marker
│   ├── inference.py                # CameraPipeline, MotionGator, ExamMalpracticeAnalyzer & H.264 clip exporter
│   ├── event_manager.py            # SQLite persistence across 4 tables (events, security_events, energy_*)
│   └── config_manager.py           # Camera configuration loader/saver backed by storage/config.json
├── ui/
│   ├── static/                     # Static frontend assets
│   └── templates/
│       └── index.html              # Obsidian Command-Center dashboard, EDGE LIVE telemetry & Incident Modal
├── storage/
│   ├── config.json                 # Active multi-camera configuration & ROI definitions
│   ├── db/
│   │   └── campus.sqlite3          # SQLite forensic database
│   ├── clips/                      # Exported browser-playable MP4/WebM incident video clips
│   ├── screenshots/                # Saved event snapshots and padded intruder crops
│   └── *.mp4 / *.MP4               # Configured demonstration video streams
├── final_latex_report/
│   ├── main_report.tex             # LaTeX report root document
│   ├── main_report.pdf             # Compiled final mini-project report
│   ├── *.tex / references.bib      # Report chapters, appendices, and references
│   └── images/                     # Architecture diagrams, timeline, charts, and UI screenshots
├── yolov8n.pt                      # Ultralytics YOLOv8 nano detection weights
└── yolov8n-pose.pt                 # Ultralytics YOLOv8 nano 17-keypoint pose weights
```

---

## Quick Start

1. **Install dependencies** (inside your Python virtual environment):
   ```bash
   pip install -r requirements.txt
   ```
2. **Start the platform**:
   ```bash
   python run.py
   ```
3. **Open the Command-Center Dashboard**:
   Navigate to `http://localhost:8000` in your browser. Local MP4 streams initialize paused on Frame 0 until started via **Play** or **Play All**.

---

## Team Members & Guide

- **Deekshitha S** (`1SI24CI011`)
- **Karthik B M** (`1SI24AD020`)
- **Varun Shekaregowda** (`1SI24CI059`)
- **Vinay R** (`1SI24CI062`)
- **Project Guide:** Dr. N R Sunitha, Professor, Department of CSE, Siddaganga Institute of Technology, Tumakuru-03
