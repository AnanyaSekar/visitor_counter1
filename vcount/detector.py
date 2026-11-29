"""YOLOv8n-face detector: boxes, scores and 5 landmarks (eyes, nose, mouth corners)."""
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

REG_MAX = 16
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float, source-frame pixels
    score: float
    kps: np.ndarray  # (5, 2): left eye, right eye, nose, left mouth, right mouth (image left/right)

    @property
    def size(self):
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


class Detector:
    def __init__(self, model_path, input_size, conf, nms_iou=0.45, session=None):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")
        self.model_path = model_path
        self.size = input_size
        self.conf = conf
        self.nms_iou = nms_iou
        self.conf_logit = float(np.log(conf / (1.0 - conf))) if (0 < conf < 1) else 0.0
        
        if session is not None:
            self.session = session
        else:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        
        # The exported network has a fixed det_input_size x det_input_size input, so the anchor grids are
        # fixed too and are built once here.
        self.anchors = {}
        for s in STRIDES:
            n = input_size // s
            ys, xs = np.mgrid[0:n, 0:n]
            self.anchors[s] = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) + 0.5
        self._canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        self._last_rwh = None

    def _preprocess(self, frame):
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        rw, rh = round(w * scale), round(h * scale)
        if self._last_rwh != (rw, rh):
            if self._last_rwh is not None:
                self._canvas.fill(114)
            self._last_rwh = (rw, rh)
        # Use INTER_LINEAR directly into the preallocated letterbox canvas.
        cv2.resize(frame, (rw, rh), dst=self._canvas[:rh, :rw], interpolation=cv2.INTER_LINEAR)
        # YOLO models are trained on RGB; swapRB converts the BGR frame.
        return cv2.dnn.blobFromImage(self._canvas, 1 / 255.0, swapRB=True), scale, w, h

    def detect(self, frame):
        blob, scale, w, h = self._preprocess(frame)
        outputs = self.session.run(None, {self.input_name: blob})

        boxes, scores, kpss = [], [], []
        for out in outputs:
            stride = self.size // out.shape[2]
            p = out[0].reshape(out.shape[1], -1).T  # (cells, 64 + 1 + 15)
            keep = p[:, 4 * REG_MAX] >= self.conf_logit
            if not keep.any():
                continue
            p = p[keep]
            score = 1.0 / (1.0 + np.exp(-p[:, 4 * REG_MAX]))
            anchor = self.anchors[stride][keep]
            dfl = p[:, : 4 * REG_MAX].reshape(-1, 4, REG_MAX)
            dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
            dist = (dfl / dfl.sum(axis=2, keepdims=True)) @ np.arange(REG_MAX, dtype=np.float32)
            box = np.concatenate([anchor - dist[:, :2], anchor + dist[:, 2:]], axis=1) * stride
            kps = p[:, 4 * REG_MAX + 1 :].reshape(-1, 5, 3)[:, :, :2]
            kps = (kps * 2.0 + (anchor[:, None, :] - 0.5)) * stride
            boxes.append(box)
            scores.append(score)
            kpss.append(kps)
        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.nms_iou)
        return [Detection(boxes[i], float(scores[i]), kpss[i]) for i in np.array(idx).ravel()]
