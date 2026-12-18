## Stage C controlled architecture screening (stage-c-screening-v2) — 2026-12-07

- Protocol: `research/deepseek-gate-a/stage-c-screening-v2.json` (v1 preserved)
- Source commit: `a1a742df211e06a15b79c0e8bea89ce063ba3f3c`
- Records: 72 runs (72 completed, 0 failed) in `experiments/r1e4/results/stage-c-screening-v2/raw/`
- Results: `experiments/r1e4/results/stage-c-screening-v2/RESULTS.md`; aggregate: `aggregate.csv`

| task | arch | L8 | L16 | L32 | L64 | L128 |
|---|---|---|---|---|---|---|
| registers2 | gru | 0.445 | 0.253 | 0.257 | 0.266 | 0.290 |
| registers2 | tied1 | 0.445 | 0.253 | 0.257 | 0.266 | 0.290 |
| registers2 | tied2 | 0.347 | 0.221 | 0.221 | 0.232 | 0.243 |
| registers2 | fixed | 0.388 | 0.238 | 0.254 | 0.266 | 0.268 |
| registers2 | random | 0.248 | 0.204 | 0.205 | 0.217 | 0.219 |
| registers2 | learned_soft_soft | 0.512 | 0.261 | 0.276 | 0.285 | 0.292 |
| registers2 | learned_hard_hard | 0.430 | 0.244 | 0.265 | 0.272 | 0.282 |
| registers2 | learned_soft_hard | 0.501 | 0.268 | 0.267 | 0.289 | 0.289 |
| routing | gru | 0.069 | 0.063 | 0.058 | 0.068 | 0.056 |
| routing | tied1 | 0.069 | 0.063 | 0.058 | 0.068 | 0.056 |
| routing | tied2 | 0.066 | 0.069 | 0.062 | 0.066 | 0.054 |
| routing | fixed | 0.058 | 0.064 | 0.066 | 0.057 | 0.052 |
| routing | random | 0.065 | 0.060 | 0.065 | 0.058 | 0.063 |
| routing | learned_soft_soft | 0.059 | 0.068 | 0.056 | 0.063 | 0.061 |
| routing | learned_hard_hard | 0.065 | 0.065 | 0.061 | 0.063 | 0.062 |
| routing | learned_soft_hard | 0.062 | 0.071 | 0.063 | 0.065 | 0.060 |
| perm_s3 | gru | 0.316 | 0.332 | 0.344 | 0.313 | 0.328 |
| perm_s3 | tied1 | 0.316 | 0.332 | 0.344 | 0.313 | 0.328 |
| perm_s3 | tied2 | 0.319 | 0.320 | 0.351 | 0.314 | 0.330 |
| perm_s3 | fixed | 0.318 | 0.334 | 0.331 | 0.326 | 0.329 |
| perm_s3 | random | 0.314 | 0.325 | 0.323 | 0.323 | 0.338 |
| perm_s3 | learned_soft_soft | 0.321 | 0.326 | 0.346 | 0.333 | 0.326 |
| perm_s3 | learned_hard_hard | 0.311 | 0.331 | 0.342 | 0.330 | 0.331 |
| perm_s3 | learned_soft_hard | 0.328 | 0.324 | 0.337 | 0.340 | 0.331 |

Historical evidence integration (`AETHER-experimental-evidence.zip`, R1.E0/E1/E2): pending — archive not supplied.
