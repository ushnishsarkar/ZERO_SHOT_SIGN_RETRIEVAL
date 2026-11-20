"""Convert the OpenHands WLASL checkpoints to the plain state dicts that baseline_openhands.py loads.

Download wlasl_slgcn.zip and wlasl_stgcn.zip from release checkpoints_v1 of AI4Bharat/OpenHands
(https://github.com/AI4Bharat/OpenHands/releases/tag/checkpoints_v1), then

    python third_party/openhands_ckpt/convert_openhands.py wlasl_slgcn.zip wlasl_stgcn.zip

Each zip holds a PyTorch Lightning checkpoint (*.ckpt); its state_dict is saved as wlasl_<model>.pt next to this
file. The checkpoint is unpickled (weights_only=False), so only convert files from the official release. Check the
result by rerunning `python baseline_openhands.py --model slgcn` and comparing with
runs/baseline_openhands-slgcn/results.json.
"""
import io
import os
import sys
import zipfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

for path in sys.argv[1:]:
    name = os.path.splitext(os.path.basename(path))[0]          # wlasl_slgcn / wlasl_stgcn
    with zipfile.ZipFile(path) as z:
        ckpts = [m for m in z.namelist() if m.endswith(".ckpt")]
        assert len(ckpts) == 1, (path, ckpts)
        ck = torch.load(io.BytesIO(z.read(ckpts[0])), map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    assert any(k.startswith("model.encoder.") for k in sd), "unexpected checkpoint layout"
    torch.save(sd, os.path.join(HERE, f"{name}.pt"))
    print(name, len(sd), "tensors")
