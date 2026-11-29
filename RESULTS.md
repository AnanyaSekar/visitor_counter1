# Performance & Evaluation Results: Katomaran Visitor Counter

This document records the actual measured benchmarks across all five hackathon evaluation videos on `main` (`6cb2d5a`), Stage 1 (`9f84ab2`), and Stage 2 (`stage-1-recognition-memory` working tree).

---

## 1. Hardware & Software Environment

- **Machine**: Apple M5 (arm64), 10 logical CPU cores, 16 GB RAM, macOS 26.7.3
- **Execution Mode**: CPU-only (`CPUExecutionProvider`, no GPU)
- **Python**: 3.14.7 (`.venv`)
- **Key Packages**: `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `numpy==2.3.5`, `psutil==7.2.2`, `pytest==9.1.1`
- **Models**: `models/yolov8n-face.onnx` and `models/w600k_mbf.onnx` (original weights unchanged)

---

## 2. Five-Video Benchmark Comparison (3-Run Medians)

Each configuration was evaluated with `eval.py` over **3 sequential runs** per video (`detection_frame_skip=2`, `match_threshold=0.4`, `det_conf=0.5`).

| Video Source | Version | Median FPS | Median Wall (s) | Median Peak RAM (MB) | Median CPU (s) | ArcFace Calls | Visitors / Events | Event Match vs. `main` |
|---|---|---:|---:|---:|---:|---:|---|---|
| `record_20250620_190324.mp4` (60s, 2688×1520) | `main` (`6cb2d5a`) | 43.15 | 35.09 | 599 | 320.4 | 30 | 3 / 6 | — |
| | Stage 1 (`9f84ab2`) | 46.36 | 32.68 | 569 | 299.4 | 21 | 3 / 6 | 6/6 (`PASS`) |
| | **Stage 2** | **64.91** | **23.42** | **474** | **149.2** | **21** | **3 / 6** | **6/6 (`PASS`)** |
| `video_sample1.mp4` (8s, 3840×2160) | `main` (`6cb2d5a`) | 30.78 | 8.14 | 855 | 73.6 | 15 | 5 / 10 | — |
| | Stage 1 (`9f84ab2`) | 29.32 | 8.54 | 831 | 74.9 | 14 | 5 / 10 | 10/10 (`PASS`) |
| | **Stage 2** | **53.84** | **4.80** | **730** | **36.3** | **14** | **5 / 10** | **10/10 (`PASS`)** |
| `record_20250620_185210.mp4` (60s, 2688×1520) | `main` (`6cb2d5a`) | 41.89 | 36.14 | 595 | 327.7 | 99 | 3 / 6 | — |
| | Stage 1 (`9f84ab2`) | 46.11 | 32.88 | 596 | 305.9 | 85 | 3 / 6 | 6/6 (`PASS`) |
| | **Stage 2** | **65.02** | **23.39** | **500** | **153.5** | **85** | **3 / 6** | **6/6 (`PASS`)** |
| `record_20250620_191029.mp4` (60s, 2688×1520) | `main` (`6cb2d5a`) | 50.75 | 29.88 | 574 | 277.1 | 1 | 1 / 2 | — |
| | Stage 1 (`9f84ab2`) | 47.40 | 31.97 | 550 | 287.8 | 1 | 1 / 2 | 2/2 (`PASS`) |
| | **Stage 2** | **68.45** | **22.24** | **465** | **140.0** | **1** | **1 / 2** | **2/2 (`PASS`)** |
| `record_20250620_191230.mp4` (60s, 2688×1520) | `main` (`6cb2d5a`) | 43.01 | 35.26 | 565 | 316.8 | 41 | 3 / 6 | — |
| | Stage 1 (`9f84ab2`) | 40.87 | 37.03 | 555 | 321.3 | 33 | 3 / 6 | 6/6 (`PASS`) |
| | **Stage 2** | **67.60** | **22.51** | **510** | **145.1** | **33** | **3 / 6** | **6/6 (`PASS`)** |

*(Historical reference: the repository's original pre-optimization Windows scorecard in `baseline.json` on `record_20250620_190324.mp4` recorded `13.41 FPS`, `113.52s`, `899 MB` peak RAM, `6` events, `3` visitors.)*

---

## 3. Crash Recovery & Unit Test Verification

- **Kill Test (`eval.py --kill-after 5` on `record_20250620_190324.mp4`)**:
  - Process killed immediately after a SQLite write (`SIGKILL`), verified with `check_after_kill()`, then resumed into the same output directory (`out_bench_stage2_killtest/`).
  - Result: **`Output check PASS: 7 events, 3 visitors`** — every DB row and JSONL line matched its face crop with zero torn JSONL lines or missing files.
- **Unit Tests (`.venv/bin/python tests/run_tests.py -v`)**: **14/14 passed** (covering IoU, tracking, visits, gallery capacity/retention, throttling, warm-up, crossing-path ID switches, occlusion/re-entry, store crash reconciliation, preallocated canvas pixel equivalence, and `VideoSource.read(decode=False)` skip + EOF semantics).

---

## 4. Known Limitations

- **Single-Embedding Restart**: SQLite persists the initial registration embedding per `face_id`; additional pose/lighting embeddings retained up to `max_embeddings_per_id` exist in memory for the current run.
- **RTSP Live Streams**: `LiveSource` reconnection and latest-frame dropping are preserved, though live RTSP streams were not benchmarked against an external camera server in this offline evaluation.
- **Demo**: No video recording of a live demo has been captured yet.

All reported figures represent actual measured execution metrics from `eval.py` and `pytest`.
