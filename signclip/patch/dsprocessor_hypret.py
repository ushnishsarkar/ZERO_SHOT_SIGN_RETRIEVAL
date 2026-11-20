"""
D15 (hypret-dev/the analysis plan): SignCLIP's recipe trained on the hypret ASL-Citizen MediaPipe archives.

Replaces only the data source of SignCLIPMetaProcessor (tensorflow_datasets) with our NPZ archives: the same clips,
glosses and official splits as the hypret encoders (cache/asl_meta.json). Each clip becomes a pose_format Pose with
MediaPipe Holistic component names in pose_format's convention (x * width, y * height, raw z; missing landmarks are
zero with confidence 0). The face mesh is absent from our archives, so FACE_LANDMARKS is all-missing and is dropped
by `pose_components` in the config. Everything after the Pose (normalisation, legs hidden, augmentation, text
prompt, filtering of clips longer than max_video_len) is SignCLIPMetaProcessor's / PoseProcessor's own code.
"""
import json
import os
import random
from collections import defaultdict

import numpy as np
from pose_format import Pose
from pose_format.numpy import NumPyPoseBody
from pose_format.pose_header import PoseHeader, PoseHeaderDimensions
from pose_format.utils.holistic import holistic_components

from .processor import MetaProcessor
from .dsprocessor_sign import SignCLIPPoseProcessor

N_FACE = 468


def holistic_header(width, height):
    return PoseHeader(version=0.2, dimensions=PoseHeaderDimensions(width=width, height=height, depth=0),
                      components=holistic_components("XYZC", 0))


def npz_to_pose(path):
    """Our archive (left_hand[0:21], right_hand[21:42], pose[42:75]; NaN = missing) -> holistic Pose."""
    z = np.load(path)
    meta = json.loads(str(z["metadata_json"]))
    w, h, fps = int(meta["width"]), int(meta["height"]), float(meta["fps"])
    xyz = z["coordinates"].astype(np.float32)            # [T, 75, 3], normalised image coords, NaN if missing
    conf = z["confidence"].astype(np.float32)            # hands: presence, pose: visibility
    valid = z["valid"] & np.isfinite(xyz).all(-1)
    xyz = np.where(valid[..., None], xyz, 0.0) * np.array([w, h, 1.0], np.float32)
    conf = np.where(valid, conf, 0.0)
    T = xyz.shape[0]
    lh, rh, body = slice(0, 21), slice(21, 42), slice(42, 75)
    # holistic order: POSE(33), FACE(468), LEFT_HAND(21), RIGHT_HAND(21), POSE_WORLD(33; not in our archives)
    data = np.concatenate([xyz[:, body], np.zeros((T, N_FACE, 3), np.float32), xyz[:, lh], xyz[:, rh],
                           np.zeros((T, 33, 3), np.float32)], 1)
    c = np.concatenate([conf[:, body], np.zeros((T, N_FACE), np.float32), conf[:, lh], conf[:, rh],
                        np.zeros((T, 33), np.float32)], 1)
    body_ = NumPyPoseBody(fps=fps, data=data[:, None], confidence=c[:, None])
    return Pose(holistic_header(w, h), body_)


def asl_clips(npz_root, cache_meta):
    """(npz path, gloss, split) for every clip of our ASL-Citizen cache, in cache order."""
    index = json.load(open(os.path.join(npz_root, "index.json")))["videos"]
    path = {e["uid"]: os.path.join(npz_root, e["npz"]) for e in index}
    return [(path[m["uid"]], m["label"], m["split"], m["uid"]) for m in json.load(open(cache_meta))]


class HypretASLCitizenMetaProcessor(MetaProcessor):
    def __init__(self, config):
        super().__init__(config)
        random.seed(42)  # as SignCLIPMetaProcessor
        self.config = config
        self.split = config.split
        self.pose_processer = SignCLIPPoseProcessor(config)
        want = {"train": "train", "valid": "val", "test": "test"}["test" if config.train_for_test else self.split]
        self.data = []
        n_raw = 0
        for p, gloss, split, uid in asl_clips(config.hypret_npz_root, config.hypret_cache_meta):
            if split != want:
                continue
            n_raw += 1
            T = int(np.load(p, mmap_mode="r")["coordinates"].shape[0])
            if not (0 < T <= config.max_video_len):  # as SignCLIPMetaProcessor
                continue
            tag = "<en> <ase>" if config.sp_universal_tagging else "<American Sign Language>"
            self.data.append(dict(id=f"asl_citizen_{uid}", path=p, text=f"{tag} {gloss}"))
            if config.hypret_limit and len(self.data) >= config.hypret_limit:  # smoke tests only
                break
        print(f"In total {n_raw} raw {want} examples, {len(self.data)} wellformed.")
        if self.split == "train":
            random.shuffle(self.data)
        self.text_to_idxs = defaultdict(list)
        for idx, d in enumerate(self.data):
            self.text_to_idxs[d["text"]].append(idx)
        print("Total classes:", len(self.text_to_idxs))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        d = self.data[idx]
        return idx, d["text"], self.pose_processer(npz_to_pose(d["path"]))
