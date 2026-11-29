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
