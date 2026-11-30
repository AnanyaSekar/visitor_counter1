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

- **Execution Mode**: CPU-only (`CPUExecutionProvider`)
- **Benchmark Machine**: Apple M5 (arm64), 10 logical CPU cores, 16 GB RAM, macOS 26.7.3 (compatible with Windows / Linux)
- **Python & Runtime**: Python 3.14.7, ONNX Runtime 1.31.1, OpenCV 4.14.0.94, NumPy 2.3.5
- **GPU**: Not required (pure CPU execution)

---

## 4. Installation & Setup

### Prerequisites
- Python 3.11, 3.12, 3.13, or 3.14
- Git

### Setup Instructions

```bash
# Clone the repository
git clone https://github.com/AnanyaSekar/visitor_counter1.git
cd visitor_counter1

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
  "cv_num_threads": 1,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "max_embeddings_per_id": 20,
  "recognition_interval_frames": 4,
  "recognition_warmup_embeddings": 3,
  "recognition_quality_delta": 0.15,
  "embedding_duplicate_threshold": 0.95,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

- `num_threads`: Intra-op threads for ONNX Runtime (`0` = auto-capped at `min(6, cpu_count)` to avoid oversubscription).
- `cv_num_threads`: OpenCV worker threads (`1` avoids thread-pool contention with ONNX Runtime).
- `detection_frame_skip`: Interval for YOLO face detection (`2` = every 2nd frame; skipped video frames use `VideoCapture.grab()`).
- `det_input_size`: Detector input resolution (`640×640`).
- `det_conf`: Confidence score cutoff for face detection.
- `min_face_px`: Minimum face bounding box dimension in pixels to filter distant background clutter.
- `track_max_age_s`: Time window (seconds) to keep track alive without detection association.
- `exit_grace_s`: Sighting grace window before an exit event is triggered.
- `registration_min_quality`: Minimum crop quality required for gallery face registration.
- `match_threshold`: Cosine similarity threshold for ArcFace identity verification (`0.4`).
- `max_embeddings_per_id`: Maximum in-memory gallery embeddings retained per visitor (`20`, keeping registration anchor at index `0`).
- `recognition_interval_frames`: Periodic re-verification cadence (in detection cycles) for recognized tracks (`4`).
- `recognition_warmup_embeddings`: Bounded post-registration warm-up embeddings before throttling engages (`3`).
- `recognition_quality_delta`: Minimum quality improvement to trigger early gallery refinement (`0.15`).
- `embedding_duplicate_threshold`: Cosine similarity cutoff above which near-duplicate embeddings are skipped (`0.95`).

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

1. **Bounded Quality-Aware Gallery & Matrix Caching (Stage 1)**: Fixed unbounded `Gallery.embs` growth (`max_embeddings_per_id=20`), added near-duplicate filtering (`0.95`), and cached per-ID embedding matrices.
2. **Quality-Gated Recognition Throttling & Warm-up (Stage 1)**: Added fast pre-quality gating before `warpAffine`/`Laplacian`, bounded gallery warm-up (`3` embeddings), `recognition_interval_frames=4` throttling, and ambiguity/overlap `needs_reverify` triggers for crossing paths.
3. **ONNX Runtime & OpenCV Thread Tuning (Stage 2)**: Configured `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `intra_op_num_threads=min(6, cpu_count)`, and `cv_num_threads=1` to eliminate CPU thread oversubscription.
4. **Preallocated Detector Letterbox Canvas (Stage 2)**: Reused the `640×640` uint8 canvas with direct `cv2.resize(..., dst=...)` in `Detector._preprocess()`.
5. **Decoder `grab()` Fast-Skipping (Stage 2)**: Used `VideoCapture.grab()` on skipped video-file frames (`detection_frame_skip > 1`), avoiding unnecessary YUV→BGR conversion while preserving RTSP `LiveSource`, timestamps, and frame counts.
6. **Crash-Resilient Persistence**: Preserved crop-before-commit ordering, SQLite transaction safety, and `events.jsonl` startup reconciliation (`--kill-after 5` verified `PASS`).

### Results Summary (3-Run Medians on Apple M5, CPU-Only)

- **`record_20250620_190324.mp4`**: **64.91 FPS** (vs. `43.15` FPS on `main` `6cb2d5a`, `46.36` FPS on Stage 1 `9f84ab2`), **474 MB** peak RAM, **6/6** events matched.
- **All 5 evaluation videos**: **53.84 – 68.45 FPS** (1.80x – 2.73x real-time, including 4K `video_sample1.mp4`), **100% event matching** against `main` (`6cb2d5a`). See [RESULTS.md](RESULTS.md) for full scorecards.

---

## 9. Assumptions and Limitations

- **Lighting & Occlusion**: Severe low-light conditions or occlusions below `registration_min_quality` (0.5) will delay registration until an acceptable crop is observed.
- **Extreme Crowds**: Highly overlapping heads rely on IoU association; dense occlusions may benefit from spatial distance tracking.
- **RTSP Streams**: Network latency and packet drops are handled via automatic reconnection, but extreme network dropouts may pause frame ingestion.

---
## Demo Video

Watch the project demonstration on YouTube:

[AI-Based Visitor Counter – Katomaran Hackathon Demo](https://youtu.be/sixB9rgRNM4)

This video demonstrates the visitor counting system, face detection and recognition pipeline, entry and exit event generation, performance benchmarks, and automated tests.

This project is a part of a hackathon run by https://katomaran.com
