"""D15: embed the CISLR dictionary (gallery) and query NPZs with a retrained SignCLIP model, as embed_signclip.py.

    python signclip/embed_signclip_cislr.py --seed 0   (signclip_hypret environment)
  -> runs/SignCLIP_noface_s{seed}/emb/cislr_{gallery,queries}_emb.npy (+ _uids.json), one row per NPZ, sorted path order
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MMPT = os.path.join(ROOT, "third_party", "signclip-fairseq", "examples", "MMPT")
sys.path.insert(0, MMPT)
sys.path.insert(0, ROOT)
from paths import CISLR  # noqa: E402
C = os.path.join(CISLR, "eval")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args()
    os.chdir(MMPT)
    from mmpt.models import MMPTModel
    from mmpt.processors.dsprocessor_hypret import npz_to_pose
    from mmpt.processors.dsprocessor_sign import SignCLIPPoseProcessor
    from mmpt.utils import recursive_config

    cfg_path = f"projects/retri/hypret/asl_citizen_scratch_noface_s{a.seed}.yaml"
    model, tokenizer, aligner = MMPTModel.from_pretrained(cfg_path, video_encoder=None)
    model.eval().cuda()
    cfg = recursive_config(cfg_path).dataset
    cfg.split = "test"
    pp = SignCLIPPoseProcessor(cfg)
    assert not pp.is_training
    L = model.max_video_len
    caps, cmasks = aligner._build_text_seq(tokenizer("", add_special_tokens=False)["input_ids"])
    out_dir = os.path.join(ROOT, "runs", f"SignCLIP_noface_s{a.seed}", "emb")
    for part in ("gallery", "queries"):
        files = sorted(glob.glob(os.path.join(C, f"{part}_npz", "**", "*.npz"), recursive=True))
        uids, embs, n_trunc, n_empty = [], [], 0, 0
        for s in range(0, len(files), a.batch):
            feats, ok = [], []
            for f in files[s:s + a.batch]:
                x = pp(npz_to_pose(f))
                if len(x) == 0:
                    n_empty += 1
                    continue
                n_trunc += len(x) > L
                feats.append(x[:L])
                uids.append(json.loads(str(np.load(f)["metadata_json"]))["identity"]["video"]["uid"])
            B = len(feats)
            v = torch.zeros(B, L, feats[0].shape[1])
            vm = torch.zeros(B, L, dtype=torch.bool)
            for i, x in enumerate(feats):
                v[i, :len(x)] = torch.from_numpy(x).float()
                vm[i, :len(x)] = True
            with torch.inference_mode():
                o = model.model(caps[None].repeat(B, 1).cuda(), cmasks[None].repeat(B, 1).cuda(), v.cuda(), vm.cuda())
            embs.append(o["pooled_video"].float().cpu().numpy())
        E = np.concatenate(embs)
        assert len(E) == len(uids) and np.isfinite(E).all()
        np.save(os.path.join(out_dir, f"cislr_{part}_emb.npy"), E)
        json.dump(uids, open(os.path.join(out_dir, f"cislr_{part}_uids.json"), "w"))
        print(f"cislr {part}: {len(E)} of {len(files)} NPZs (empty {n_empty}), truncated to {L}: {n_trunc}", flush=True)


if __name__ == "__main__":
    main()
