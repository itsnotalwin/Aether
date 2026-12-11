# Hypothesis Registry (2026-12-07)

Original IDs from frozen `HYPOTHESES.md` files are canonical. RESULTS.md relabelings are flagged, not propagated. Verdicts use aggregate/code evidence only.

## R1.E3 originals (`experiments/r1e3/HYPOTHESES.md` @ `66f3976`)

Frozen decision rule: ≥10 fresh paired seeds (10–19), matched params **and** inference compute; support requires beating `gru_matched`/`tied_matched` beyond paired uncertainty on ≥1 OOD metric, or <10 pt loss under 25% removal while the baseline loses more.

| ID | Original claim (paraphrase) | Outcome (1,200-step follow-up) | RESULTS.md label |
|---|---|---|---|
| H1 | Learned routing beats fixed/random | **Falsified as stated** — sign-MIXED vs fixed on all tasks; stable only vs random on compose | — |
| H2 | Learned-routing module specialization (essential subsets via ablation) | **Unsupported** — no swap/duplicate functional test; essential subsets seed-dependent | RESULTS §12 "H2 falsified" tests **original H3**, not H2 |
| H3 | PRRT beats param-matched GRU | **Falsified except compose** (parity/carry8 stable losses; compose +0.277 stable, but task confounded — data.py bag-computable) | Labeled "H2" in RESULTS §12 |
| H4 | SCRB strongest on parity / adaptive compute | **Falsified on fresh seeds** — 0.854 bimodal vs exploratory 0.999; loses to gru_matched −0.146 stable | "H4 falsified" (coincidentally aligned) |
| H5 | Graceful degradation under partial removal | **Partially supported** — 25% masks raise accuracy (0.762→0.865 exploratory); dropout-trained degrades gracefully vs plain | "H6 falsified" overstates (see H6) |
| H6 | Dropout-trained degrades more gracefully under removal | **Partially supported at 25%**; complete unavailability = chance, but original H6 never promised surviving complete removal | RESULTS §12 "H6 falsified (no fault tolerance)" conflates H5/H6 with a stronger claim |
| H7 | Routing entropy → specialization evidence | **Unsupported** — entropy ≠ functional specialization | — |
| H8 | (budget/convergence) 1,200 steps under-trains PRRT | **Supported as caveat** — only 5/10 seeds converge at 1,200; frozen 3,000-step plan + 6,000-step replication not run | RESULTS.md:128-135 |

Note: original R1.E3 H1–H8 wording lives in `HYPOTHESES.md`; paraphrases above preserve intent. RESULTS §12 headings must not be cited as original IDs.

## AETHER-X001 originals (`experiments/aether-x001/HYPOTHESES.md` @ `4c31a7a`)

| ID | Original claim | Outcome | RESULTS.md label |
|---|---|---|---|
| H1 | Private modules (independently trained) compose | **Falsified (bounded)** — E2: chance at L≥4 despite ≈100% single-step | Confirmed under permuted label |
| H2 | Shared codebook composes | **Supported (bounded)** — 100% to L32 with snap; collapses ≥L64; codebook supervision confound (H3) | "H2 confirmed" |
| H3 | Codebook = extra semantic supervision (confound) | **Supported as confound** — must be costed/controlled before crediting architecture | — |
| H4 | Frame alignment via anchors recovers composition | **Supported (bounded, linear only)** — E3 linear a16 L8=1.00 (snap-on); MLP untested | "H4 confirmed" |
| H5 | Same-convention replacement preserves accuracy (≤2 pp L8 / ≤5 pp L32, zero retrained params in remaining modules) | **Not tested** — code copies codecs + repr_id with donor; wrong_perm trains same deterministic perm32 (seed 888) | "H7 confirmed (L=1 only)" overstates |
| H6 | MLP adapter ≥ linear | **Unsupported** — saved E3 grid is 16/16 linear; no MLP aggregates | "H6 confirmed" has no evidence |
| H7 | Coverage/local-steps effects (E6) | **Misstated** — E6 code builds `shared`, coverage=null; measures local steps on shared system only | E6 section text wrong |

X001 RESULTS.md permutes H1–H7 vs this registry. Cite original IDs.

## R1.E4 hypotheses (`experiments/r1e4/HYPOTHESES.md` @ `de419e8`)

H1–H10 defined for corrected infrastructure; **0 training runs executed** — all untested. Stage B gate: `perm_s3` + `carry_chain` rejected as order-sensitive probes (shortcut analysis). No verdicts exist yet; do not cite R1.E4 as evidence for or against any hypothesis.
