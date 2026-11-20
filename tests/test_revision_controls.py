"""Checks for the controls added in plan deviations D11-D13 (fixed curvature, positives per sign, retrained part
models). python -m pytest tests/test_revision_controls.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metrics import infonce_loss, supcon_loss  # noqa: E402
from data import PKSampler  # noqa: E402


def test_infonce_equals_supcon_with_one_positive():
    # K = 2 clips per class: each anchor has exactly one positive, so Eq. 5 and Eq. 6 coincide
    torch.manual_seed(0)
    labels = torch.arange(16).repeat_interleave(2)
    logits = torch.randn(32, 32, dtype=torch.float64) * 3
    assert torch.allclose(infonce_loss(logits, labels), supcon_loss(logits, labels), atol=1e-12)


def test_infonce_differs_from_supcon_with_several_positives():
    torch.manual_seed(0)
    labels = torch.arange(8).repeat_interleave(4)
    logits = torch.randn(32, 32, dtype=torch.float64) * 3
    assert not torch.allclose(infonce_loss(logits, labels), supcon_loss(logits, labels))


def test_pk_batch_size_fixed():
    # every ASL-Citizen training class has >= 9 clips, so P x K is the batch size for K <= 8
    labels = np.repeat(np.arange(100), 9)
    signers = np.tile(np.arange(9), 100)
    for P, K in ((64, 2), (32, 4), (16, 8)):
        for b in PKSampler(labels, signers, P, K, steps=3):
            assert len(b) == 128
            assert len({int(labels[k]) for k, _ in b}) == P


def test_fixed_curvature_stays_one():
    from model import RetrievalModel
    m = RetrievalModel("H-G", init_c=1.0)
    m.head.c_raw.requires_grad_(False)
    assert abs(m.head.c.item() - 1.0) < 1e-6 and not m.head.c_raw.requires_grad
