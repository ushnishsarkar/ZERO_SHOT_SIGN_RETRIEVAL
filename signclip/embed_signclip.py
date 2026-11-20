"""D15: embed our target clips with a SignCLIP model retrained on our ASL-Citizen archives (frozen).

Run with the signclip_hypret environment:
    python signclip/embed_signclip.py --seed 0 [--datasets asl autsl ...]
  -> runs/SignCLIP_noface_s{seed}/emb/{dataset}_emb.npy (+ _uids.json), one row per clip of cache/{dataset}_meta.json,
     in cache order.

Each clip: our raw (untrimmed) MediaPipe archive -> holistic Pose (dsprocessor_hypret.npz_to_pose) -> SignCLIP's
test-time PoseProcessor (no augmentation) -> first 256 frames -> video encoder with the true frame mask
(MMPTModel.forward pads every clip to max_video_len and masks the padding; we call the wrapped model the same way,
so a clip's embedding does not depend on its batch). Output: pooled_video.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MMPT = os.path.join(ROOT, "third_party", "signclip-fairseq", "examples", "MMPT")
sys.path.insert(0, ROOT)
sys.path.insert(0, MMPT)
from prep import DATASETS, ROOT as DATA_ROOT  # noqa: E402

DEFAULT = ("asl", "autsl", "slovo", "include", "lsa64", "wlpsl", "ssl", "fdmse")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--datasets", nargs="+", default=list(DEFAULT))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--cfg", default=None, help="training config (default: the D15 run of --seed)")
    ap.add_argument("--out", default=None, help="run folder name (default: SignCLIP_noface_s{seed})")
    ap.add_argument("--limit", type=int, default=None, help="first N clips only (smoke tests)")
    a = ap.parse_args()
    os.chdir(MMPT)  # SignCLIP configs use paths relative to MMPT
    from mmpt.models import MMPTModel
    from mmpt.processors.dsprocessor_hypret import npz_to_pose
    from mmpt.processors.dsprocessor_sign import SignCLIPPoseProcessor
    from mmpt.utils import recursive_config

    # training config, as demo_sign.py does: MMPTModel.from_pretrained loads eval.save_path/checkpoint_best.pt
    cfg_path = a.cfg or f"projects/retri/hypret/asl_citizen_scratch_noface_s{a.seed}.yaml"
    model, tokenizer, aligner = MMPTModel.from_pretrained(cfg_path, video_encoder=None)
    model.eval().cuda()
    cfg = recursive_config(cfg_path).dataset
    cfg.split = "test"
    pp = SignCLIPPoseProcessor(cfg)
    assert not pp.is_training
    L = model.max_video_len
    caps, cmasks = aligner._build_text_seq(tokenizer("", add_special_tokens=False)["input_ids"])
    out_dir = os.path.join(ROOT, "runs", a.out or f"SignCLIP_noface_s{a.seed}", "emb")
    os.makedirs(out_dir, exist_ok=True)

    for name in a.datasets:
        folder = os.path.join(DATA_ROOT, DATASETS[name])
        path = {e["uid"]: os.path.join(folder, e["npz"])
                for e in json.load(open(os.path.join(folder, "index.json")))["videos"]}
        meta = json.load(open(os.path.join(ROOT, "cache", f"{name}_meta.json")))[:a.limit]
        embs, n_trunc = [], 0
        for s in range(0, len(meta), a.batch):
            feats = []
            for m in meta[s:s + a.batch]:
                f = pp(npz_to_pose(path[m["uid"]]))
                n_trunc += len(f) > L
                feats.append(f[:L])
            B = len(feats)
            v = torch.zeros(B, L, feats[0].shape[1])
            vm = torch.zeros(B, L, dtype=torch.bool)
            for i, f in enumerate(feats):
                v[i, :len(f)] = torch.from_numpy(f).float()
                vm[i, :len(f)] = True
            with torch.inference_mode():
                o = model.model(caps[None].repeat(B, 1).cuda(), cmasks[None].repeat(B, 1).cuda(), v.cuda(), vm.cuda())
            if s == 0:  # the video tower is separate from the text tower (MMFusionSeparate): check it
                c2, m2 = aligner._build_text_seq(tokenizer("<en> <ase> HOUSE", add_special_tokens=False)["input_ids"])
                with torch.inference_mode():
                    o2 = model.model(c2[None].repeat(B, 1).cuda(), m2[None].repeat(B, 1).cuda(), v.cuda(), vm.cuda())
                assert torch.allclose(o["pooled_video"], o2["pooled_video"]), "video embedding depends on text"
            embs.append(o["pooled_video"].float().cpu().numpy())
        E = np.concatenate(embs)
        assert len(E) == len(meta) and np.isfinite(E).all()
        np.save(os.path.join(out_dir, f"{name}_emb.npy"), E)
        json.dump([m["uid"] for m in meta], open(os.path.join(out_dir, f"{name}_uids.json"), "w"))
        print(f"{name}: {len(E)} clips, dim {E.shape[1]}, truncated to {L} frames: {n_trunc}", flush=True)


if __name__ == "__main__":
    main()
