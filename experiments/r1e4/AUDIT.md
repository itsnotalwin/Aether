# R1.E4 audit of R1.E3

## Scope and immutable baseline

Reviewed implementation: `66f39764c098784863e2fe3e22fcf321fbe58500`, also tagged `r1e3-reviewed-66f3976`. The local branch `research/deepseek-aether-001` and its remote-tracking ref matched this commit before R1.E4 work; no post-review source changes were found. `baseline-sha256.csv` records hashes of the reviewed Python and Markdown evidence. R1.E3 remains unchanged and exploratory, including its defects and failed runs.

The second-stage table in the assignment was treated as historical evidence, not a confirmatory baseline: its 1,200-step budget differs from the frozen 3,000-step plan.

## Verified implementation defects

| Area | Verified evidence | Scientific consequence |
|---|---|---|
| Learned routing | `r1e3/models.py:51-80`: soft gates are used for training, but evaluation selects `argmax`; soft inference invokes only the selected module | Unintended train/inference mismatch; reported soft-routing compute is not mixture compute |
| Fixed routing | `r1e3/models.py:65-68`: hop index, not token position, determines the module | With four modules and two hops, only two modules are visited |
| Complete unavailability | `r1e3/models.py:46`: module zero is forcibly restored | Cannot support a claim of complete module-failure tolerance |
| RIM competition | `r1e3/models.py:165,176`: a shared key produces identical mechanism scores | No meaningful mechanism competition |
| RIM state | `r1e3/models.py:184-185`: a common mean/mixed state is assigned back to all mechanisms | Eliminates the independence the control should test |
| SCRB halting | `r1e3/models.py:115-120`: hard threshold and Python break; ponder is a step counter | `train.py:69-70` adds a ponder penalty, but it cannot teach halting parameters through gradients |
| SCRB communication | Shared input and transformation plus mean readout; no inter-cell message operation | Must not be described as genuine cell communication |
| Runner reuse | `r1e3/run_grid.py:36-39`, `confirm.py:34-37`: filename-only skip | Can silently mix steps, configurations or source revisions |
| Result durability | `r1e3/train.py:109`: direct JSON write | Interrupted writes can corrupt evidence; no failed-run/resume schema |
| Memory accounting | `r1e3/train.py:8-11`: unsupported Windows process memory becomes zero | Zero is unavailable evidence, not a measurement |
| Composition | `r1e3/data.py:50-57,169-173`: target is a length offset plus zero-symbol count modulo six | Does not establish order-sensitive general composition |
| Carry8 | `r1e3/data.py:118-143`: shorter widths are padded; only the first eight columns matter | Confounds width generalization, carry propagation and irrelevant-suffix robustness |
| Graph reachability | `r1e3/data.py:64-77`: absorbing state and degenerate long-length labels | Long-length success need not indicate graph reasoning |
| Compute controls | PRRT uses two hops while tied recurrence uses one | Advantage cannot be attributed specifically to routing |
| RIM fidelity | No independent input competition with distinct queries and preserved inactive states | Historical superiority over this baseline is not evidence about functional RIM |

## Benchmark and interpretation defects

- `biggraph` is a useful non-degenerate fixed transition system, but one fixed graph is not evidence of generalization to unseen graphs.
- Active parameter counts do not establish FLOP-, latency-, memory- or storage-matched comparisons.
- The previous aggregation does not provide all required confidence intervals, effect sizes, failure and convergence summaries.
- Simulated availability masks are not internet fault-tolerance evidence. Ignored removal masks are not evidence at all.
- SCRB's initial parity result did not consistently reproduce; neither universal failure nor adaptive computation is established.

## Evidence preservation and network status

Historical configurations, raw results, aggregates and reports are retained. New code and outputs live only under `experiments/r1e4/`. A remote fetch attempt failed with Windows Schannel `SEC_E_NO_CREDENTIALS`; local remote-tracking evidence was available, but push access must be verified separately rather than inferred.

## Audit disposition

All listed areas require correction or narrower wording. The original PRRT composition result remains worth investigating because it was positive across seeds against GRU, but the fixed-routing difference was small and routing, depth, parameter count and optimization were confounded. No general architectural superiority claim survives this audit.
