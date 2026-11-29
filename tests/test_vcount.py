import os
import shutil
import tempfile
import numpy as np
import pytest
from pathlib import Path

from vcount.align import ARCFACE_DST, similarity_transform, frontalness
from vcount.detector import Detection
from vcount.tracker import Tracker, Track, iou
from vcount.visits import Visits, Event
from vcount.recognition import Gallery
from vcount.store import Store


def test_iou():
    box1 = np.array([[0, 0, 10, 10]])
    box2 = np.array([[0, 0, 10, 10]])
    assert np.isclose(iou(box1, box2)[0, 0], 1.0)

    box3 = np.array([[10, 10, 20, 20]])
    assert np.isclose(iou(box1, box3)[0, 0], 0.0)


def test_tracker_association():
    tracker = Tracker(max_age_s=1.0, iou_threshold=0.3)
    kps = np.zeros((5, 2), dtype=np.float32)
    det1 = Detection(np.array([100, 100, 200, 200], dtype=np.float32), 0.9, kps)

    matched, new, removed = tracker.update([det1], t=0.0)
    assert len(new) == 1
    assert len(matched) == 0
    assert len(removed) == 0
    tr_id = new[0].track_id

    # Next frame with overlapping box
    det2 = Detection(np.array([105, 102, 205, 202], dtype=np.float32), 0.92, kps)
    matched, new, removed = tracker.update([det2], t=0.1)
    assert len(matched) == 1
    assert matched[0].track_id == tr_id
    assert len(new) == 0

    # Old track expires after max_age_s
    matched, new, removed = tracker.update([], t=1.5)
    assert len(removed) == 1
    assert removed[0].track_id == tr_id


def test_visits_entry_exit():
    visits = Visits(exit_grace_s=2.0)
    crop = np.zeros((50, 50, 3), dtype=np.uint8)
    bbox = np.array([10, 10, 60, 60])

    ev = visits.seen(1, 1.0, bbox, crop, 1.0, bbox, crop)
    assert ev is not None
    assert ev.event == "entry"
    assert ev.face_id == 1
    assert ev.video_time_s == 1.0

    # Next sightings do not create new entry
    ev2 = visits.seen(1, 2.0, bbox, crop, 1.0, bbox, crop)
    assert ev2 is None

    # Expire after grace period
    expired = visits.expire(5.0)
    assert len(expired) == 1
    assert expired[0].event == "exit"
    assert expired[0].face_id == 1
    assert expired[0].video_time_s == 2.0


def test_gallery_matching():
    gallery = Gallery(threshold=0.4, max_per_id=4)
    v1 = np.random.randn(512).astype(np.float32)
    v1 /= np.linalg.norm(v1)

    gallery.add(1, v1)
    best_id, sim = gallery.match(v1)
    assert best_id == 1
    assert np.isclose(sim, 1.0, atol=1e-4)

    # Orthogonal / negative vector does not match
    v_other = -v1
    best_id2, sim2 = gallery.match(v_other)
    assert best_id2 is None
    assert sim2 < 0.4


def test_store_and_crash_reconcile():
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        v = np.ones(512, dtype=np.float32)
        v /= np.linalg.norm(v)

        fid = store.add_face(v, 1.5)
        assert fid == 1

        crop = np.zeros((30, 30, 3), dtype=np.uint8)
        ev = Event(1, "entry", 1.5, np.array([10, 20, 50, 60]), crop)
        store.add_event(ev)
        store.close()

        # Reopen store and ensure it reconciles
        store2 = Store(tmpdir)
        faces = store2.load_faces()
        assert len(faces) == 1
        assert faces[0][0] == 1
        store2.close()


def _unit_vec(seed, dim=512):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _frontal_kps(x1=100.0, y1=100.0, w=100.0, h=100.0):
    return np.array(
        [
            [x1 + 0.3 * w, y1 + 0.35 * h],
            [x1 + 0.7 * w, y1 + 0.35 * h],
            [x1 + 0.5 * w, y1 + 0.55 * h],
            [x1 + 0.35 * w, y1 + 0.75 * h],
            [x1 + 0.65 * w, y1 + 0.75 * h],
        ],
        dtype=np.float32,
    )


def _textured_frame(h=240, w=320):
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_gallery_capacity_and_retention():
    gallery = Gallery(threshold=0.4, max_per_id=4, duplicate_threshold=0.95)
    anchor = _unit_vec(1)
    gallery.add(1, anchor, quality=0.6)

    # Near-duplicate of anchor should be skipped
    near_dup = anchor + 0.01 * _unit_vec(2)
    near_dup /= np.linalg.norm(near_dup)
    gallery.add(1, near_dup, quality=0.9)
    assert len(gallery.embs[1]) == 1

    # Add distinct embeddings up to capacity=4
    for s, q in [(10, 0.55), (11, 0.65), (12, 0.75)]:
        gallery.add(1, _unit_vec(s), quality=q)
    assert len(gallery.embs[1]) == 4
    assert np.allclose(gallery.embs[1][0], anchor)

    # Adding a lower-quality embedding when full should not evict higher-quality ones
    low_q_emb = _unit_vec(13)
    gallery.add(1, low_q_emb, quality=0.50)
    assert len(gallery.embs[1]) == 4
    assert gallery.similarity(1, low_q_emb) < 0.95

    # Adding a higher-quality embedding should replace the lowest-quality extra (0.55)
    high_q_emb = _unit_vec(14)
    gallery.add(1, high_q_emb, quality=0.95)
    assert len(gallery.embs[1]) == 4
    assert np.allclose(gallery.embs[1][0], anchor)
    assert gallery.similarity(1, high_q_emb) > 0.99


class _StubDetector:
    def __init__(self, frames_dets):
        self.frames_dets = frames_dets
        self.idx = 0

    def detect(self, frame):
        dets = self.frames_dets[self.idx] if self.idx < len(self.frames_dets) else []
        self.idx += 1
        return dets


class _StubEmbedder:
    def __init__(self, emb_fn):
        self.emb_fn = emb_fn
        self.calls = 0

    def embed(self, aligned_bgr):
        self.calls += 1
        return self.emb_fn(self.calls, aligned_bgr)


def test_pipeline_embedding_cache_and_throttling():
    from vcount.pipeline import Pipeline

    frame = _textured_frame()
    det = Detection(np.array([100, 100, 200, 200], dtype=np.float32), 0.95, _frontal_kps())
    emb1 = _unit_vec(101)

    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "max_embeddings_per_id": 20,
        "recognition_interval_frames": 4,
        "recognition_warmup_embeddings": 0,
        "recognition_quality_delta": 0.15,
        "embedding_duplicate_threshold": 0.95,
        "track_max_age_s": 1.0,
        "exit_grace_s": 2.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        detector = _StubDetector([[det] for _ in range(6)])
        embedder = _StubEmbedder(lambda *_: emb1)
        pipe = Pipeline(cfg, detector, embedder, store)

        for i in range(6):
            pipe.process(frame, t=i * 0.1)

        # Frame 0: registers (1st embed). Frames 1..3: throttled (0 embeds).
        # Frame 4: interval=4 reached (2nd embed). Frame 5: throttled.
        assert embedder.calls == 2
        assert len(pipe.gallery.embs[1]) == 1  # duplicate skipped
        store.close()


def test_pipeline_identity_continuity_and_multiple_visitors():
    from vcount.pipeline import Pipeline

    frame = _textured_frame()
    det_a = Detection(np.array([40, 40, 140, 140], dtype=np.float32), 0.95, _frontal_kps(40, 40, 100, 100))
    det_b = Detection(np.array([180, 40, 280, 140], dtype=np.float32), 0.95, _frontal_kps(180, 40, 100, 100))
    emb_a = _unit_vec(201)
    emb_b = _unit_vec(202)

    # Sequence: A+B appear -> both disappear for 1.5s (> max_age_s=0.5, < exit_grace_s=3.0) -> A+B reappear
    sequence = [
        (0.0, [det_a, det_b]),
        (0.1, [det_a, det_b]),
        (1.0, []),  # tracks expire
        (2.0, [det_a, det_b]),  # new tracks, should match existing IDs without duplicate registration
    ]
    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "max_embeddings_per_id": 20,
        "recognition_interval_frames": 10,
        "recognition_quality_delta": 0.15,
        "embedding_duplicate_threshold": 0.95,
        "track_max_age_s": 0.5,
        "exit_grace_s": 3.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        detector = _StubDetector([dets for _, dets in sequence])
        # Alternate returning emb_a and emb_b based on crop mean or call order
        call_map = [emb_a, emb_b, emb_a, emb_b]
        embedder = _StubEmbedder(lambda c, *_: call_map[(c - 1) % len(call_map)])
        pipe = Pipeline(cfg, detector, embedder, store)

        for t, _ in sequence:
            pipe.process(frame, t=t)
        pipe.finish()

        rows = store.db.execute("SELECT face_id, event FROM events ORDER BY id").fetchall()
        faces_count = store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
        assert faces_count == 2  # no duplicate registration
        entries = [r for r in rows if r[1] == "entry"]
        exits = [r for r in rows if r[1] == "exit"]
        assert len(entries) == 2
        assert len(exits) == 2
        store.close()


def test_pipeline_crossing_visitors_and_id_switch():
    from vcount.pipeline import Pipeline

    frame = _textured_frame(240, 400)
    emb_a = _unit_vec(301)
    emb_b = _unit_vec(302)

    # Distinct positions -> overlapping/crossing (with IoU >= 0.3 per step) -> swapped identities
    det_a0 = Detection(np.array([60, 40, 160, 140], dtype=np.float32), 0.95, _frontal_kps(60, 40, 100, 100))
    det_b0 = Detection(np.array([200, 40, 300, 140], dtype=np.float32), 0.95, _frontal_kps(200, 40, 100, 100))

    # Crossing frame: boxes overlap at center (x=160..200)
    det_a_cross = Detection(np.array([100, 40, 200, 140], dtype=np.float32), 0.95, _frontal_kps(100, 40, 100, 100))
    det_b_cross = Detection(np.array([160, 40, 260, 140], dtype=np.float32), 0.95, _frontal_kps(160, 40, 100, 100))

    # After crossing: tracker keeps Track 1 on det_1_after (now carrying emb_b) and Track 2 on det_2_after (now carrying emb_a)
    det_1_after = Detection(np.array([110, 40, 210, 140], dtype=np.float32), 0.95, _frontal_kps(110, 40, 100, 100))
    det_2_after = Detection(np.array([170, 40, 270, 140], dtype=np.float32), 0.95, _frontal_kps(170, 40, 100, 100))

    # Use a large interval (10) to prove ambiguity trigger forces immediate re-verification on overlap/swap
    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "max_embeddings_per_id": 20,
        "recognition_interval_frames": 10,
        "recognition_quality_delta": 0.15,
        "embedding_duplicate_threshold": 0.95,
        "track_max_age_s": 1.0,
        "exit_grace_s": 2.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        detector = _StubDetector([
            [det_a0, det_b0],
            [det_a_cross, det_b_cross],
            [det_1_after, det_2_after],
        ])
        # Frame 0: A, B; Frame 1 (overlap): A, B; Frame 2 (swapped): B on track 1, A on track 2
        seq_embs = [emb_a, emb_b, emb_a, emb_b, emb_b, emb_a]
        embedder = _StubEmbedder(lambda c, *_: seq_embs[c - 1])
        pipe = Pipeline(cfg, detector, embedder, store)

        pipe.process(frame, t=0.0)
        assert [tr.face_id for tr in pipe.tracker.tracks] == [1, 2]

        pipe.process(frame, t=0.1)
        # Overlapping tracks should have triggered re-verification immediately
        assert embedder.calls == 4

        pipe.process(frame, t=0.2)
        # Swapped identities corrected immediately despite recognition_interval_frames=10
        assert [tr.face_id for tr in pipe.tracker.tracks] == [2, 1]
        assert store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == 2
        assert pipe.gallery.similarity(1, emb_b) < 0.4
        assert pipe.gallery.similarity(2, emb_a) < 0.4
        store.close()


def test_pipeline_temporary_occlusion_and_reentry():
    from vcount.pipeline import Pipeline

    frame = _textured_frame()
    det = Detection(np.array([100, 100, 200, 200], dtype=np.float32), 0.95, _frontal_kps())
    emb = _unit_vec(401)

    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "max_embeddings_per_id": 20,
        "recognition_interval_frames": 4,
        "recognition_warmup_embeddings": 0,
        "recognition_quality_delta": 0.15,
        "embedding_duplicate_threshold": 0.95,
        "track_max_age_s": 1.0,
        "exit_grace_s": 2.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        detector = _StubDetector([[det], [], [], [det], [], [], [], [det]])
        embedder = _StubEmbedder(lambda *_: emb)
        pipe = Pipeline(cfg, detector, embedder, store)

        # Initial entry
        pipe.process(frame, t=0.0)
        tr_id = pipe.tracker.tracks[0].track_id

        # Temporary occlusion (< track_max_age_s=1.0)
        pipe.process(frame, t=0.4)
        pipe.process(frame, t=0.6)
        assert len(pipe.tracker.tracks) == 1
        assert pipe.tracker.tracks[0].track_id == tr_id
        assert pipe.tracker.tracks[0].face_id == 1

        # Long disappearance (> exit_grace_s=2.0) -> exit
        pipe.process(frame, t=2.0)
        pipe.process(frame, t=3.0)
        assert len(pipe.tracker.tracks) == 0

        # Re-entry -> matches face_id=1 without duplicate registration
        pipe.process(frame, t=4.0)
        pipe.finish()

        rows = store.db.execute("SELECT face_id, event FROM events ORDER BY id").fetchall()
        assert store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == 1
        assert rows == [(1, "entry"), (1, "exit"), (1, "entry"), (1, "exit")]
        store.close()


def test_removed_track_releases_state():
    from vcount.pipeline import Pipeline

    frame = _textured_frame()
    det = Detection(np.array([100, 100, 200, 200], dtype=np.float32), 0.95, _frontal_kps())
    emb = _unit_vec(501)

    tr_sample = Track(1, det, 0.0, 0.0, det.bbox.copy())
    assert not hasattr(tr_sample, "last_emb")
    assert not hasattr(tr_sample, "last_emb_t")

    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "max_embeddings_per_id": 20,
        "recognition_interval_frames": 4,
        "recognition_warmup_embeddings": 0,
        "recognition_quality_delta": 0.15,
        "embedding_duplicate_threshold": 0.95,
        "track_max_age_s": 0.5,
        "exit_grace_s": 2.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        detector = _StubDetector([[det], []])
        embedder = _StubEmbedder(lambda *_: emb)
        pipe = Pipeline(cfg, detector, embedder, store)

        pipe.process(frame, t=0.0)
        tr = pipe.tracker.tracks[0]
        assert tr.first_crop is None  # released after visit opened

        pipe.process(frame, t=1.0)  # expires track
        assert len(pipe.tracker.tracks) == 0
        assert tr.first_crop is None
        assert tr.needs_reverify is False
        store.close()


def test_pipeline_gallery_warmup_and_reappearance():
    from vcount.pipeline import Pipeline

    frame = _textured_frame()
    det = Detection(np.array([100, 100, 200, 200], dtype=np.float32), 0.95, _frontal_kps())

    # Construct embeddings reproducing the 185210 failure:
    # emb0 matches emb1/emb2 (>= 0.4), but emb_reappear only matches emb2 (>= 0.4) and is < 0.4 to emb0.
    e0 = _unit_vec(601)
    e_orth1 = _unit_vec(602)
    e_orth1 = e_orth1 - np.dot(e_orth1, e0) * e0
    e_orth1 /= np.linalg.norm(e_orth1)

    e_orth2 = _unit_vec(603)
    e_orth2 = e_orth2 - np.dot(e_orth2, e0) * e0 - np.dot(e_orth2, e_orth1) * e_orth1
    e_orth2 /= np.linalg.norm(e_orth2)

    emb0 = e0
    emb1 = 0.65 * e0 + np.sqrt(1.0 - 0.65**2) * e_orth1
    emb2 = 0.50 * e0 + np.sqrt(1.0 - 0.50**2) * e_orth2
    # Cosine similarity of emb_reappear with emb0 is 0.36 (< 0.4), with emb2 is ~0.99 (>= 0.4)
    emb_reappear = 0.36 * e0 + np.sqrt(1.0 - 0.36**2) * e_orth2

    cfg = {
        "detection_frame_skip": 1,
        "min_face_px": 32,
        "registration_min_quality": 0.5,
        "match_threshold": 0.4,
        "max_embeddings_per_id": 20,
        "recognition_interval_frames": 4,
        "recognition_warmup_embeddings": 3,
        "recognition_quality_delta": 0.15,
        "embedding_duplicate_threshold": 0.95,
        "track_max_age_s": 0.5,
        "exit_grace_s": 3.0,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        store = Store(tmpdir)
        # Frames 0..6 with det (7 frames), then disappearance at t=2.0 (>0.5s), then reappearance at t=2.5
        detector = _StubDetector([[det] for _ in range(7)] + [[], [], [det]])
        seq = [emb0, emb1, emb2, emb2, emb_reappear]
        embedder = _StubEmbedder(lambda c, *_: seq[c - 1])
        pipe = Pipeline(cfg, detector, embedder, store)

        # Frame 0: register (call 1)
        # Frame 1, 2: warm-up collects emb1, emb2 (calls 2, 3) -> gallery reaches 3 embeddings
        # Frame 3, 4, 5: normal throttling (4-frame interval) skips embed
        # Frame 6: periodic re-verify (call 4)
        for i in range(7):
            pipe.process(frame, t=i * 0.1)

        assert embedder.calls == 4
        assert len(pipe.gallery.embs[1]) == 3

        # Track expires (< exit_grace_s) then person reappears
        pipe.process(frame, t=2.0)
        assert len(pipe.tracker.tracks) == 0
        pipe.process(frame, t=2.5)
        pipe.finish()

        # Matched existing face_id=1 via warm-up embedding emb2; no duplicate registration
        assert embedder.calls == 5
        assert store.db.execute("SELECT COUNT(*) FROM faces").fetchone()[0] == 1
        rows = store.db.execute("SELECT face_id, event FROM events ORDER BY id").fetchall()
        assert rows == [(1, "entry"), (1, "exit")]
        store.close()


def test_detector_preallocated_canvas_equivalence():
    import cv2
    from vcount.detector import Detector

    class _DummyInp:
        name = "images"

    class _DummySession:
        def get_inputs(self):
            return [_DummyInp()]

    det = Detector("unused.onnx", 640, 0.5, session=_DummySession())
    for (h, w) in [(1080, 1920), (1520, 2688), (480, 360)]:
        frame = _textured_frame(h, w)
        blob, scale, fw, fh = det._preprocess(frame)
        assert (fw, fh) == (w, h)

        ref_scale = 640 / max(h, w)
        rw, rh = round(w * ref_scale), round(h * ref_scale)
        ref_canvas = np.full((640, 640, 3), 114, np.uint8)
        ref_canvas[:rh, :rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
        ref_blob = cv2.dnn.blobFromImage(ref_canvas, 1 / 255.0, swapRB=True)

        assert scale == ref_scale
        assert np.array_equal(blob, ref_blob)


def test_video_source_grab_skip_and_eof():
    import threading
    import cv2
    from vcount.pipeline import Pipeline, run
    from vcount.source import VideoSource

    # Write a 5-frame synthetic video file and verify skip=1 and skip=2
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "test.avi"
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (160, 120))
        assert writer.isOpened()
        for i in range(5):
            frm = np.full((120, 160, 3), i * 40, dtype=np.uint8)
            writer.write(frm)
        writer.release()

        for skip in (1, 2):
            seen_frames = []

            class _RecordingDetector:
                def detect(self, frame):
                    seen_frames.append(int(frame[0, 0, 0]))
                    return []

            cfg = {
                "detection_frame_skip": skip,
                "min_face_px": 32,
                "registration_min_quality": 0.5,
                "match_threshold": 0.4,
                "track_max_age_s": 1.0,
                "exit_grace_s": 2.0,
            }
            out_dir = Path(tmpdir) / f"out_{skip}"
            store = Store(out_dir)
            pipe = Pipeline(cfg, _RecordingDetector(), _StubEmbedder(lambda *_: _unit_vec(1)), store)
            src = VideoSource(str(vid_path))
            metrics = run(pipe, src, threading.Event())
            src.close()
            store.close()

            assert src.ended is True
            assert metrics["frames_read"] == 5
            assert metrics["frames_processed"] == 5
            expected_indices = list(range(0, 5, skip))
            assert len(seen_frames) == len(expected_indices)
            # MJPG compression may shift pixel values slightly; verify monotonic order matches expected frames
            for got, idx in zip(seen_frames, expected_indices):
                assert abs(got - idx * 40) <= 5
