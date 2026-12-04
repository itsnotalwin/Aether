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
    "biggraph":  (6, 6),   # 6-node directed graph, node ids 0/1 branch; predict final node
    "carry":     (2, 4),   # 2-bit ripple-carry adder: carry out; needs intermediate state
    "carry8":    (2, 8),   # 8-bit ripple-carry adder; final (carry,sum) byte; long carry chain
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
    elif task == "biggraph":
        # 6-node directed graph, non-degenerate: each node has two out-edges chosen by the
        # low bit of the symbol; symbols >= 2 are self-loops. Start at node 0, predict the
        # final node id (6 classes). Requires multi-step state, not a last-symbol shortcut.
        #   0 -> 1 (sym0) / 2 (sym1);  1 -> 3 / 4;  2 -> 4 / 5;
        #   3 -> 5 / 0;  4 -> 0 / 1;  5 -> 2 / 3
        nxt_tab = ((1, 2), (3, 4), (4, 5), (5, 0), (0, 1), (2, 3))
        x = torch.randint(V, (n, length), generator=rng)
        node = torch.zeros(n, dtype=torch.long)
        for sym in x.T:
            adv = torch.zeros_like(node)
            for nid in range(6):
                a, b = nxt_tab[nid]
                m = node == nid
                adv = torch.where(m & (sym == 0), torch.full_like(node, a), adv)
                adv = torch.where(m & (sym == 1), torch.full_like(node, b), adv)
                adv = torch.where(m & (sym >= 2), node, adv)
            node = adv
        y = node
    elif task == "carry":
        # 2-bit ripple-carry addition, LSB first, one (a,b) pair per column. Columns past the
        # 2-bit operands are zero-padded, so any even length is valid; the carry must be
        # propagated through intermediate state, so the last symbol alone is uninformative.
        # 4 output classes: (carry_out, sum_msb) packed as carry*2 + sum bit.
        x = torch.randint(V, (n, length), generator=rng)
        if length % 2:
            x = torch.cat([x, torch.zeros(n, 1, dtype=x.dtype)], dim=1)
        a = x[:, 0::2]
        b = x[:, 1::2]
        w = a.shape[1]
        if w < 2:   # degenerate length-1 input: pad with a zero column
            a = torch.cat([a, torch.zeros(n, 2 - w, dtype=a.dtype)], dim=1)
            b = torch.cat([b, torch.zeros(n, 2 - w, dtype=b.dtype)], dim=1)
        carry = torch.zeros(n, dtype=torch.long)
        c0 = (a[:, 0] + b[:, 0]) // 2          # carry into column 1
        s1 = a[:, 1] + b[:, 1] + c0
        carry = s1 // 2                        # carry out of the MSB column
        s_last = s1 % 2                        # sum bit of the MSB column
        y = (carry * 2 + s_last).clamp(0, 3)
    elif task == "carry8":
        # 8-bit ripple-carry adder, LSB first, one (a,b) pair per column. Columns past 8 are
        # zero-padded. Output class = final byte (carry_out as bit 7) -> 8 classes... but the
        # sum byte needs 8 bits, so C=8 packs (carry_out, sum_msb) only? No: we use C=8 to
        # encode the low 3 sum bits plus carry. Keep it simple and informative: class =
        # (carry_out * 4 + (sum_byte % 4)) -> 8 classes, needs the full carry chain.
        x = torch.randint(V, (n, length), generator=rng)
        if length % 2:
            x = torch.cat([x, torch.zeros(n, 1, dtype=x.dtype)], dim=1)
        a = x[:, 0::2]
        b = x[:, 1::2]
        w = a.shape[1]
        if w < 8:
            a = torch.cat([a, torch.zeros(n, 8 - w, dtype=a.dtype)], dim=1)
            b = torch.cat([b, torch.zeros(n, 8 - w, dtype=b.dtype)], dim=1)
        carry = torch.zeros(n, dtype=torch.long)
        for i in range(8):
            s = a[:, i] + b[:, i] + carry
            carry = s // 2
        sum_byte = torch.zeros(n, dtype=torch.long)
        carry_in = torch.zeros(n, dtype=torch.long)
        for i in range(8):
            s = a[:, i] + b[:, i] + carry_in
            sum_byte = sum_byte + (s % 2) * (2 ** i)
            carry_in = s // 2
        y = (carry * 4 + (sum_byte % 4)).clamp(0, 7)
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
    if task == "biggraph":
        nxt = ((1, 2), (3, 4), (4, 5), (5, 0), (0, 1), (2, 3))
        node = 0
        for v in row:
            if v <= 1:
                node = nxt[node][v]
        return node
    if task == "carry":
        width = min(len(row) // 2, 2)     # only the low 2 columns are real operands
        if width < 2:                     # degenerate length-1 input: zero-pad
            row = list(row) + [0, 0]
            width = 2
        carry = 0
        for j in range(width):
            s = row[2 * j] + row[2 * j + 1] + carry
            carry = s // 2
        # sum bit of the most significant real column (width-1)
        carry_in = 0
        for j in range(width - 1):
            s = row[2 * j] + row[2 * j + 1] + carry_in
            carry_in = s // 2
        s_last = (row[2 * (width - 1)] + row[2 * (width - 1) + 1] + carry_in) % 2
        return carry * 2 + s_last
    if task == "carry8":
        row = list(row)
        while len(row) < 16:
            row += [0, 0]
        carry = 0
        sum_byte = 0
        for i in range(8):
            s = row[2 * i] + row[2 * i + 1] + carry
            sum_byte += (s % 2) * (2 ** i)
            carry = s // 2
        return carry * 4 + (sum_byte % 4)
    raise ValueError(task)


def validate_all(lengths=(2, 4, 8, 13, 24), n=128, seed=404):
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