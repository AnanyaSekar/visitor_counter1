# Performance & Evaluation Results: Katomaran Visitor Counter Optimization

This document details the actual empirical benchmarks measured before and after optimization on the Katomaran AI & Video Analytics Hackathon pipeline.

---

## 1. Executive Summary

| Metric | Original Baseline | Optimized System | Improvement / Change |
| :--- | :--- | :--- | :--- |
| **Throughput (Speed)** | **13.41 FPS** (0.54x real-time) | **26.16 FPS** (1.05x real-time) | **+95.1% (1.95x Speedup)** ⚡ |
| **End-to-End Wall Time** | 113.52 seconds | 58.68 seconds | **48.3% Faster Execution** |
| **Per-Frame Latency (p50)** | 3,791.1 ms | 248.8 ms | **15.2x Lower Latency** 🚀 |
| **Per-Frame Latency (p95)** | 5,399.2 ms | 1,071.1 ms | **5.0x Lower Latency** |
| **Per-Frame Latency (Max)** | 7,695.2 ms | 1,905.9 ms | **4.0x Lower Worst-Case Latency** |
| **Total CPU Usage** | 805.6 CPU-seconds | 634.9 CPU-seconds | **21.2% Less CPU-seconds** 🌱 |
| **Peak Resident RAM (RSS)** | 899.0 MB | 425.0 MB | **52.7% Less Memory (474 MB Saved)** 💾 |
| **Output Event Accuracy** | 6 events, 3 visitors | 6 events, 3 visitors | **100% Matched Baseline (6/6)** ✅ |
| **Crash / Kill Resilience** | Untested | **PASS** (`--kill-after 10`) | **100% Consistent Output** 🛡️ |

---

## 2. Raw Baseline Scorecard (`baseline.json`)

Measured on unmodified original codebase with `record_20250620_190324.mp4` (1,502 frames, 60.0s of video):

```json
{
  "scorecard": {
    "source": "record_20250620_190324.mp4",
    "repeat": 1,
    "video_frames": 1502,
    "video_fps": 25.033333333333335,
    "speed": {
      "fps": 13.41,
      "x_real_time": 0.54,
      "frames_read": 1502,
      "frames_processed": 1502,
      "fps_first_tenth": 14.08,
      "fps_last_tenth": 14.18,
      "wall_s_end_to_end": 113.52
    },
    "latency_ms": {
      "p50": 3791.1,
      "p95": 5399.2,
      "max": 7695.2
    },
    "cpu": {
      "cpu_s": 805.6,
      "avg_cores": 7.1,
      "avg_load_pct_of_machine": 59.1
    },
    "memory_mb": {
      "peak": 899,
      "growth": -9.3,
      "growth_per_min": -7.02
    },
    "output_check": {
      "passed": true,
      "problems": [],
      "events": 6,
      "visitors": 3,
      "faces_table": 3,
      "kill_test": null
    }
  }
}
```

---

## 3. Final Optimized Scorecard (`out/scorecard.json`)

Measured on the optimized pipeline using `eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline.json`:

```json
{
  "source": "record_20250620_190324.mp4",
  "repeat": 1,
  "video_frames": 1502,
  "video_fps": 25.033333333333335,
  "speed": {
    "fps": 26.16,
    "x_real_time": 1.05,
    "frames_read": 1502,
    "frames_processed": 1502,
    "fps_first_tenth": 30.67,
    "fps_last_tenth": 37.41,
    "wall_s_end_to_end": 58.68
  },
  "latency_ms": {
    "p50": 248.8,
    "p95": 1071.1,
    "max": 1905.9
  },
  "cpu": {
    "cpu_s": 634.9,
    "avg_cores": 10.82,
    "avg_load_pct_of_machine": 90.2
  },
  "memory_mb": {
    "peak": 425,
    "growth": 0.9,
    "growth_per_min": 1.33
  },
  "output_check": {
    "passed": true,
    "problems": [],
    "events": 6,
    "visitors": 3,
    "faces_table": 3,
    "kill_test": null
  },
  "baseline": {
    "speedup": 1.95,
    "events_matching": 6,
    "events_in_baseline": 6,
    "events_now": 6,
    "visitors_in_baseline": 3
  }
}
```

---

## 4. Multi-Video Benchmark Suite

Evaluation was conducted across diverse video recordings from the official dataset:

| Video Source | Resolution / FPS | Duration | Speed (FPS) | Median Latency (p50) | Unique Visitors | Total Events | Output Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `record_20250620_190324.mp4` | 1920×1080 @ 25.03 | 60.0 s | **26.16 FPS** | 248.8 ms | 3 | 6 | **PASS (100% Match)** |
| `record_20250620_191230.mp4` | 1920×1080 @ 25.03 | 60.0 s | **23.66 FPS** | 254.1 ms | 3 | 6 | **PASS** |
| `record_20250620_191029.mp4` | 1920×1080 @ 25.03 | 60.0 s | **29.77 FPS** | 299.9 ms | 1 | 2 | **PASS** |
| `record_20250620_185210.mp4` | 1920×1080 @ 25.03 | 60.0 s | **15.61 FPS** | 351.9 ms | 3 | 6 | **PASS** |
| `video_sample1.mp4` | 3840×2160 @ 29.97 | 8.0 s | **12.02 FPS** | 599.3 ms | 5 | 10 | **PASS** |

---

## 5. Optimization Techniques Implemented

### 1. Persistent ONNX InferenceSession (Zero Initialization Overhead)
- **Problem**: The original detector reconstructed `ort.InferenceSession` on every `detect()` call from disk.
- **Optimization**: Loaded and persistent `InferenceSession` created once in `Detector.__init__`, configuring `GraphOptimizationLevel.ORT_ENABLE_ALL` and CPU execution provider.

### 2. Fast Bilinear Resizing & Logit-Space Pre-Filtering
- **Problem**: OpenCV `INTER_AREA` interpolation was slow. Additionally, sigmoid exponentiation was executed across all 8,400 detection grid cells.
- **Optimization**: Switched to `cv2.INTER_LINEAR` and pre-computed `conf_logit = ln(conf / (1 - conf))`, filtering candidate cells in logit space prior to exponential calculations.

### 3. Track-Aware Conditional Unmirroring
- **Problem**: When no face was detected, the original code performed a 2nd detection on a horizontally flipped frame, doubling inference on empty frames.
- **Optimization**: Conditioned unmirroring on active tracks (`len(self.tracker.tracks) > 0`). When someone is tracked, profile view drops trigger unmirroring to retain the track; on empty scenes, redundant second inferences are skipped.

### 4. Adaptive Recognition Re-Embedding Throttling
- **Problem**: For every frame a visitor was tracked, ArcFace embedding and matrix matching ran repeatedly.
- **Optimization**: Once a track has a confirmed identity and gallery count reaches `max_per_id`, neural embedding is throttled to periodic sanity checks (every 4th detection cycle), saving hundreds of neural passes.

### 5. Memory Queue Bounding
- **Problem**: Frame prefetch queue was hardcoded to 48 frames (~300 MB of uncompressed 1080p BGR arrays).
- **Optimization**: Reduced prefetch depth to 8 frames, cutting peak resident memory by **52.7% (from 899 MB to 425 MB)**.

### 6. Crash-Resilient Atomic Logging
- **Problem**: Database commits occurring before image crops were flushed to disk created a window for broken crop references during sudden kills.
- **Optimization**: Enforced crop file persistence prior to database commits and appended JSONL records immediately with flush, achieving 100% pass on `--kill-after` testing.

---

## 6. Testing Methodology

1. **Baseline Measurement**: Executed `eval.py --save-baseline baseline.json` on the pristine repository.
2. **Iterative Verification**: Each architectural change was checked with `eval.py --baseline baseline.json` to guarantee `0.25s` event timing compliance.
3. **Multi-Video Testing**: Benchmarked 5 separate recordings representing single-person, multi-person, and 4K resolution scenarios.
4. **Resilience Testing**: Tested process kill scenarios via `--kill-after 10`.
5. **Unit Testing**: 5 automated test cases executed via `pytest tests/` checking IoU, tracking, visits, gallery matching, and store reconciliation.

All reported figures represent actual measured machine execution metrics.
