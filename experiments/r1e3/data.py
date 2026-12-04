"""R1.E3 procedural data generators + independent reference label checks.

All tasks return (x, y) where x is (n, length) int64 in [0, V) and y is (n,) int64 class in
[0, C). `reference(task, row)` is an INDEPENDENT pure-Python recomputation used by tests.py to
validate the vectorized generators. No datasets are downloaded or stored.
"""
import torch

# Per-task (V, C): vocabulary size and number of output classes.
SPEC = {
    "parity":    (2, 2),
    "modadd":    (11, 11),
    "state":     (4, 2),   # symbols 0..3 are ops; class = final bit
    "resetfree": (2, 2),   # 0 hold, 1 toggle
    "recall":    (2, 2),   # predict last symbol (copy task)
    "compose":   (6, 6),   # two interleaved op streams mod 6
    "multop":    (5, 5),   # running composition with carry, mod 5
    "graph":     (4, 2),   # node-index walk on a fixed small graph; reachability bit
}


def generate(task, n, length, rng):
    """Vectorized generator. rng is a torch.Generator. Returns (x, y) int64 CPU tensors."""
    V, C = SPEC[task]
    if task == "parity":
        x = torch.randint(V, (n, length), generator=rng)
        y = x.sum(1) % 2
    elif task == "modadd":
        x = torch.randint(V, (n, length), generator=rng)
        y = x.sum(1) % 11
    elif task == "state":
        # 0 hold, 1 toggle, 2 reset0, 3 reset1
        x = torch.randint(4, (n, length), generator=rng)
        y = torch.zeros(n, dtype=torch.long)
        for op in x.T:
            y = torch.where(op == 1, 1 - y, torch.where(op == 2, torch.zeros_like(y),
                                                        torch.where(op == 3, torch.ones_like(y), y)))
    elif task == "resetfree":
        x = torch.randint(2, (n, length), generator=rng)
        y = torch.zeros(n, dtype=torch.long)
        for op in x.T:
            y = torch.where(op == 1, 1 - y, y)
    elif task == "recall":
        x = torch.randint(V, (n, length), generator=rng)
        y = x[:, -1]
    elif task == "compose":
        # even positions: stream A (add 1 mod 6); odd positions: stream B (add 2 mod 6).
        # effect must be composed; single-stream shortcuts fail.
        x = torch.randint(V, (n, length), generator=rng)
        # even positions add 1, odd add 2 (mod 6), plus +1 when symbol==0; must be composed.
        y = torch.zeros(n, dtype=torch.long)
        for t in range(length):
            add = 1 if t % 2 == 0 else 2
            y = (y + add + (x[:, t] == 0).long()) % 6
    elif task == "multop":
        # 4 ops encoded in 0..3 plus carry; symbol 4 = no-op. state in 0..4 with carry mod 5.
        x = torch.randint(V, (n, length), generator=rng)
        y = torch.zeros(n, dtype=torch.long)
        for op in x.T:
            y = (y + torch.where(op == 4, torch.zeros_like(y), op + 1)) % 5
    elif task == "graph":
        # 4-node directed graph, branch choices matter:
        #   0 -> 1 (symbol 0) or 2 (symbol 1); 1 -> 3 (symbol 0/1); 2 -> 3 (symbol 0/1);
        #   3 -> 3 (absorbing). symbols 2/3 = self-loop (stay).
        # start node 0; predict whether node 3 is reached after the walk (reachability).
        x = torch.randint(V, (n, length), generator=rng)
        node = torch.zeros(n, dtype=torch.long)
        for sym in x.T:
            adv = torch.where(node == 0, torch.where(sym == 1, torch.full_like(node, 2),
                                                     torch.full_like(node, 1)),
                              torch.where((node == 1) | (node == 2), torch.full_like(node, 3),
                                          torch.full_like(node, 3)))
            stay = (sym >= 2) | (node == 3)
            node = torch.where(stay, node, adv)
        y = (node == 3).long()
    else:
        raise ValueError(task)
    return x, y


def reference(task, row):
    """Independent pure-Python label recomputation for one row (list of ints). Used for checks."""
    if task == "parity":
        return sum(row) % 2
    if task == "modadd":
        return sum(row) % 11
    if task == "state":
        s = 0
        for op in row:
            if op == 1: s = 1 - s
            elif op == 2: s = 0
            elif op == 3: s = 1
        return s
    if task == "resetfree":
        s = 0
        for op in row:
            if op == 1: s = 1 - s
        return s
    if task == "recall":
        return row[-1]
    if task == "compose":
        s = 0
        for t, v in enumerate(row):
            s = (s + (1 if t % 2 == 0 else 2) + (1 if v == 0 else 0)) % 6
        return s
    if task == "multop":
        s = 0
        for op in row:
            if op != 4: s = (s + op + 1) % 5
        return s
    if task == "graph":
        node = 0
        for v in row:
            if node == 0:
                nxt = 2 if v == 1 else 1
            elif node in (1, 2):
                nxt = 3
            else:
                nxt = 3
            if v >= 2 or node == 3:
                nxt = node
            node = nxt
        return 1 if node == 3 else 0
    raise ValueError(task)


def validate_all(lengths=(1, 4, 8, 13, 24), n=128, seed=404):
    """Assert every generator matches its independent reference. Returns count checked."""
    rng = torch.Generator().manual_seed(seed)
    checked = 0
    for task in SPEC:
        for L in lengths:
            x, y = generate(task, n, L, rng)
            ref = [reference(task, row) for row in x.tolist()]
            assert y.tolist() == ref, f"label mismatch task={task} L={L}"
            checked += n
    return checked


def majority(task, y):
    """Majority-class accuracy for label vector y."""
    counts = torch.bincount(y, minlength=SPEC[task][1]).float()
    return float(counts.max() / counts.sum())


if __name__ == "__main__":
    print("labels checked:", validate_all())