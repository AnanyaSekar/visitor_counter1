# Optimized Visitor Counter & Video Analytics Pipeline

High-performance, CPU-optimized unique visitor counting and entry/exit tracking pipeline for video files and live RTSP streams. Built for the **Katomaran AI & Video Analytics Hackathon**.

The system performs real-time face detection, IoU tracking, facial landmark alignment, ArcFace feature extraction, cosine similarity identity matching against a persistent gallery, and crash-resilient entry/exit event logging.

---

## 1. Project Overview & Architecture

### Workflow
1. **Frame Ingestion & Prefetching (`vcount/source.py`, `vcount/pipeline.py`)**:
   - Handles local video files (MP4, AVI, etc.) and live RTSP network streams with automated reconnection logic.
   - Decoupled bounded prefetching thread ensures zero decoder stalling with low memory overhead.
2. **Face Detection (`vcount/detector.py`)**:
   - YOLOv8n-face ONNX model operating with 5 facial landmarks (eyes, nose, mouth corners).
   - Session-persistent execution with fast bilinear resizing, vectorised logit thresholding, and Non-Maximum Suppression (NMS).
   - Track-conditional unmirroring recovers side-facing profile views without doubling compute on empty scenes.
3. **Tracking & Identity Association (`vcount/tracker.py`)**:
   - IoU-based bounding box tracking across frame intervals with configurable track lifespan (`track_max_age_s`).
4. **Facial Alignment & Quality Assessment (`vcount/align.py`)**:
   - 5-point similarity transformation (Umeyama algorithm) mapping facial landmarks to the standard 112×112 ArcFace template.
   - Crop quality gate evaluates detector score, face size, frontalness, and Laplacian sharpness variance before recognition.
5. **Face Recognition & Gallery (`vcount/recognition.py`)**:
   - InsightFace ArcFace MobileFaceNet (`w600k_mbf.onnx`) generating 512-dimensional normalized unit embeddings.
   - Gallery matching via vectorized cosine similarity matrix multiplication.
   - Adaptive re-embedding throttling prevents redundant inference on known, stable tracks.
6. **Visit Management & Event Logging (`vcount/visits.py`, `vcount/store.py`)**:
   - Debounced entry and exit state tracking with configurable grace period (`exit_grace_s`).
   - Atomic disk-and-database persistence ensures strict consistency between `visitors.db`, `events.jsonl`, `events.log`, and face-crop image files.

---

## 2. Key Technologies

- **Python**: 3.11 - 3.14+
- **Inference Engine**: ONNX Runtime (CPU Execution Provider with Graph Optimization and sequential multi-threading)
- **Computer Vision**: OpenCV (`opencv-python-headless`)
- **Numerics**: NumPy
- **Database**: SQLite3 with WAL journal mode and transaction consistency
- **Process Profiling**: `psutil`
- **Testing**: `pytest`
- **Dashboard**: `streamlit`

---

## 3. Hardware & Environment Specifications

- **Execution Mode**: CPU-only
- **Platform**: Windows AMD64 (Compatible with Linux / macOS)
- **Logical CPU Cores**: 12 logical cores (Intel / AMD multi-core)
- **RAM**: Peak memory consumption reduced from ~899 MB down to **425 MB** (52% reduction)
- **GPU**: Not required (pure CPU execution)

---

## 4. Installation & Setup

### Prerequisites
- Python 3.11, 3.12, 3.13, or 3.14
- Git

### Setup Instructions

```bash
# Clone the repository
git clone https://github.com/MOUNIKA-Prabhu/katomaran-visitor-counter-optimization.git
cd katomaran-visitor-counter-optimization

# Create virtual environment (optional but recommended)
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Download and verify required model weights (sha256 checked)
python scripts/download_models.py
```

### Video Datasets

Download videos into the `data/` directory:
- Google Drive folder: [Video Datasets](https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8)
- Or run the included download script:
  ```bash
  python scripts/download_videos.py
  ```

---

## 5. Execution Commands

### Run Visitor Counter
```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

- `--source`: Path to a video file or live stream URL (`rtsp://...`).
- `--config`: JSON configuration file (default: `config.json`).
- `--out`: Destination directory for logs, crops, metrics, and database.

### Run Performance & Consistency Evaluation (`eval.py`)
```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

Options:
- Compare against baseline:
  ```bash
  python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline.json
  ```
- Test crash resilience (kill test):
  ```bash
  python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --kill-after 10
  ```
- Run unit test suite:
  ```bash
  pytest tests/
  ```

### Optional Interactive Analytics Dashboard
Launch the web-based visual dashboard:
```bash
streamlit run dashboard.py
```

---

## 6. Configuration Details (`config.json`)

```json
{
  "num_threads": 0,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

- `num_threads`: Number of worker threads for ONNX Runtime (0 = auto-detect all available cores).
- `detection_frame_skip`: Interval for YOLO face detection (2 = every 2nd frame).
- `det_input_size`: Detector input resolution (640×640).
- `det_conf`: Confidence score cutoff for face detection.
- `min_face_px`: Minimum face bounding box dimension in pixels to filter distant background clutter.
- `track_max_age_s`: Time window (seconds) to keep track alive without detection association.
- `exit_grace_s`: Sighting grace window before an exit event is triggered.
- `registration_min_quality`: Minimum crop quality required for gallery face registration.
- `match_threshold`: Cosine similarity threshold for ArcFace identity verification.

---

## 7. Output Directory Structure

Each run outputs standard, verified files into `--out`:

```
out/
├── events.jsonl            # One JSON line per entry/exit event
├── events.log              # Timestamped human-readable pipeline log
├── visitors.db             # SQLite database storing faces and events tables
├── metrics.json            # Throughput, latency percentiles, and wall clock metrics
├── scorecard.json          # Full evaluation scorecard generated by eval.py
└── logs/
    ├── entries/YYYY-MM-DD/ # High-quality JPEG face crops for entries
    ├── exits/YYYY-MM-DD/   # High-quality JPEG face crops for exits
    └── frames/YYYY-MM-DD/  # Event reference frame snapshots
```

### Event JSONL Schema
```json
{"face_id": 1, "event": "entry", "video_time_s": 8.31, "bbox": [1742, 44, 1782, 95], "crop": "logs/entries/2026-11-29/1_entry_8.31.jpg"}
```

---

## 8. Summary of Optimizations Implemented

1. **Persistent Detector ONNX Session**: Eliminated per-frame model loading and initialization latency.
2. **Logit-Space Pre-Filtering**: Reduced exponential floating point operations on 8,400 grid cells.
3. **Track-Aware Unmirroring**: Skipped redundant mirror passes on empty scenes, cutting empty-frame compute by 50% while preserving sideways profile recovery.
4. **Adaptive Embedding Throttling**: Eliminated redundant ArcFace neural passes for stable, established tracks.
5. **Bounded Frame Prefetching**: Cut buffer depth from 48 to 8 frames, reducing resident RAM by **469 MB (52% reduction)**.
6. **Atomic Write-Before-Commit Persistence**: Wrote crop images prior to DB commits, ensuring 100% crash and kill-test resilience.

---

## 9. Assumptions and Limitations

- **Lighting & Occlusion**: Severe low-light conditions or occlusions below `registration_min_quality` (0.5) will delay registration until an acceptable crop is observed.
- **Extreme Crowds**: Highly overlapping heads rely on IoU association; dense occlusions may benefit from spatial distance tracking.
- **RTSP Streams**: Network latency and packet drops are handled via automatic reconnection, but extreme network dropouts may pause frame ingestion.

---

This project is a part of a hackathon run by https://katomaran.com
