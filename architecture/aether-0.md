# AETHER-0 — proposed specification
## Logical computation
Encode task and inputs to a latent vector z. At hop t, route to an available module i using a learned score r(z). Update z and module-private recurrent state using a GRUCell. A decoder predicts the answer. Fixed hop count is the first hard TTL; learned halting is future work.

Target study: 8–16 modules, 64/128-dimensional packets, approximately 0.5–2M parameters, 1–8 hops, FP32 initially. The exploratory pilot defaults to eight modules, width 64, four hops; actual parameter count is reported rather than assumed. The encoder is shared across all pilot controls.

## Latent interface
Pilot: FP32 vector, logical module identity, hop index, availability mask; no wire serialization. A future ABI must version shape, semantics, dtype and functional compatibility. Same shape does not imply compatible meaning.

## Training and resource accounting
Global backpropagation first. Learned routing uses hard forward selection with straight-through softmax gradients; all experts are evaluated during learned-router training. Inference executes only selected experts. Count full training cost, router cost, recurrent states, activations and memory separately. Do not equate sparsity with speed.

## Physical runtime
Local first. Later separate logical module identity from placement (CPU, GPU, cache, authorized peer). Simulate RTT, loss, churn and byte cost before WebRTC. Download/cache vs remote execution is an empirical comparison.

## Future gates
Adaptive halting, topology robustness, ternary QAT, narrow latent messages, stable replacement interfaces, local learning and browser execution are independent experimental variables.
