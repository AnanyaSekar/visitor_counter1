"""ArcFace embeddings and the per-visitor gallery they are matched against."""
import cv2
import numpy as np


class Embedder:
    """InsightFace ArcFace (w600k_mbf). Takes an aligned 112x112 BGR crop, as InsightFace does."""

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.calls = 0

    def embed(self, aligned_bgr):
        # Same preprocessing as insightface ArcFaceONNX: (x - 127.5) / 127.5, BGR -> RGB via swapRB.
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        out = self.session.run(None, {self.input_name: blob})
        self.calls += 1
        v = np.asarray(out[0][0], dtype=np.float32)
        # Unit length, so the dot product of two embeddings is their cosine similarity.
        norm = np.linalg.norm(v)
        return (v / norm).astype(np.float32, copy=False) if norm > 0 else v


class Gallery:
    """Bounded in-memory set of embeddings per face_id; a query matches the id holding its most similar embedding.

    Note: Only the initial registration embedding (index 0) is persisted in SQLite (`faces` table)
    and reloaded on restart via `Store.load_faces()`. Additional embeddings retained up to
    `max_per_id` exist in memory for the current run only.
    """

    def __init__(self, threshold, max_per_id=20, duplicate_threshold=0.95):
        # match_threshold is a cosine similarity. The default in config.json is a round starting
        # value for w600k_mbf, not tuned on any dataset.
        self.threshold = threshold
        self.max_per_id = max(1, int(max_per_id))
        self.duplicate_threshold = float(duplicate_threshold)
        self.embs = {}  # face_id -> list of embeddings; index 0 is the registration embedding
        self.qualities = {}  # face_id -> list of quality scores aligned with self.embs
        self._id_mats = {}  # face_id -> cached (N, D) float32 array
        self._matrix = None

    def add(self, face_id, emb, quality=None):
        emb = np.asarray(emb, dtype=np.float32)
        lst = self.embs.setdefault(face_id, [])
        qlst = self.qualities.setdefault(face_id, [])
        q = float(quality) if quality is not None else 1.0

        if lst:
            mat = self._id_matrix(face_id)
            sims = mat @ emb
            max_idx = int(np.argmax(sims))
            if float(sims[max_idx]) >= self.duplicate_threshold:
                # Near-duplicate embedding: only replace an extra (non-anchor) slot if quality is strictly higher.
                if max_idx > 0 and quality is not None and q > qlst[max_idx]:
                    lst[max_idx] = emb
                    qlst[max_idx] = q
                    self._invalidate(face_id)
                return

        if len(lst) < self.max_per_id:
            lst.append(emb)
            qlst.append(q)
            self._invalidate(face_id)
            return

        if self.max_per_id == 1:
            return

        # Capacity reached: keep index 0 (registration anchor), replace lowest-quality extra if better,
        # or replace the oldest extra when quality is not provided.
        extra_qualities = qlst[1:]
        worst_rel = int(np.argmin(extra_qualities))
        worst_idx = 1 + worst_rel
        if quality is not None:
            if q > qlst[worst_idx]:
                lst[worst_idx] = emb
                qlst[worst_idx] = q
                self._invalidate(face_id)
        else:
            del lst[1]
            del qlst[1]
            lst.append(emb)
            qlst.append(q)
            self._invalidate(face_id)

    def _invalidate(self, face_id):
        self._id_mats.pop(face_id, None)
        self._matrix = None

    def _id_matrix(self, face_id):
        mat = self._id_mats.get(face_id)
        if mat is None:
            mat = np.stack(self.embs[face_id])
            self._id_mats[face_id] = mat
        return mat

    def similarity(self, face_id, emb):
        if face_id not in self.embs:
            return -1.0
        return float(np.max(self._id_matrix(face_id) @ emb))

    def match(self, emb):
        """Best (face_id, similarity); face_id is None when nothing reaches the threshold."""
        if not self.embs:
            return None, -1.0
        if self._matrix is None:
            ids = [fid for fid, lst in self.embs.items() for _ in lst]
            self._matrix = (np.array(ids), np.stack([e for lst in self.embs.values() for e in lst]))
        ids, mat = self._matrix
        sims = mat @ emb
        i = int(np.argmax(sims))
        best_id, best = int(ids[i]), float(sims[i])
        return (best_id if best >= self.threshold else None), best
