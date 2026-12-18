"""R1.E3 automated tests: label validity, all-variant smoke, tiny-batch overfit, accounting.

Run: python experiments/r1e3/tests.py
Exits non-zero on failure.
"""
import sys
import torch
import torch.nn.functional as F
from data import validate_all, generate, SPEC
from models import build, total_params, active_params, PRRT, GRUEnc, Tied, RIM, SCRB

KINDS = ["learned", "fixed", "random", "scrb", "gru", "gru_matched", "tied", "tied_matched", "rim"]


def approx(a, b, t=1e-4):
    return abs(a - b) <= t


def test_labels():
    n = validate_all()
    assert n >= 5000, n
    print(f"PASS labels: {n} checked against independent references")


def test_smoke_all():
    torch.set_num_threads(1)
    for kind in KINDS:
        for task in ("parity", "state"):
            m = build(kind, task, 8, 2, 1, seed=0)
            x, y = generate(task, 8, 5, torch.Generator().manual_seed(1))
            logits, info = m(x)
            assert logits.shape == (8, SPEC[task][1]), (kind, task, logits.shape)
            assert torch.isfinite(logits).all(), (kind, task)
    print(f"PASS smoke: {len(KINDS)} kinds x 2 tasks forward finite")


def test_overfit():
    torch.set_num_threads(1)
    # Learnable variants must overfit a tiny batch (learnability gate). `random` routing is a
    # deliberately weak control and is NOT required to overfit; we only record its value.
    required = ("learned", "fixed", "scrb", "gru", "tied", "rim")
    recorded = ("random",)
    for kind in required + recorded:
        torch.manual_seed(1)
        m = build(kind, "parity", 16, 4, 2, seed=1)
        x, y = generate("parity", 16, 5, torch.Generator().manual_seed(17))
        opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
        for _ in range(400):
            m.train(); lo, _ = m(x); loss = F.cross_entropy(lo, y)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            lo, _ = m(x); acc = float((lo.argmax(-1) == y).float().mean())
        if kind in required:
            assert acc > 0.9, f"overfit fail {kind}: {acc}"
            print(f"PASS overfit {kind}: {acc:.3f}")
        else:
            print(f"INFO overfit {kind} (control, not gated): {acc:.3f}")


def test_accounting():
    m = build("learned", "parity", 24, 4, 2, seed=0)
    tot, act = total_params(m), active_params(m, "parity")
    assert act < tot, (tot, act)   # sparse inference must be cheaper than dense train
    g = build("gru", "parity", 24, 4, 2, seed=0)
    assert active_params(g, "parity") == total_params(g)
    gm = build("gru_matched", "parity", 24, 4, 2, seed=0)
    assert abs(total_params(gm) - tot) <= 0.15 * tot, (total_params(gm), tot)
    print(f"PASS accounting: PRRT total={tot} active={act}; gru_matched={total_params(gm)}")


def test_all_unavailable():
    # Force drop=1.0 -> only emergency module 0 may run; output finite, shape correct.
    m = build("learned", "state", 8, 4, 2, seed=0).eval()
    x, y = generate("state", 4, 6, torch.Generator().manual_seed(2))
    with torch.no_grad():
        lo, info = m(x, drop=1.0)
    assert torch.isfinite(lo).all() and lo.shape == (4, 2)
    print("PASS all-unavailable: emergency fallback finite")


if __name__ == "__main__":
    test_labels()
    test_smoke_all()
    test_accounting()
    test_all_unavailable()
    test_overfit()
    print("ALL TESTS PASSED")