"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads, cv_num_threads=1):
    cores = os.cpu_count() or 1
    # Cap auto intra-op threads at 6 to leave headroom for decode/prefetch and avoid E-core stragglers.
    n = num_threads if num_threads > 0 else min(6, cores)
    cv_n = cv_num_threads if cv_num_threads > 0 else 1
    cv2.setNumThreads(cv_n)
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.inter_op_num_threads = 1
    if num_threads > 0:
        so.intra_op_num_threads = num_threads
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg.get("num_threads", 0), cfg.get("cv_num_threads", 1))
    detector_session = _session(cfg["models"]["detector"], n)
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=detector_session)
    embedder = Embedder(_session(cfg["models"]["recognizer"], n))
    return detector, embedder
