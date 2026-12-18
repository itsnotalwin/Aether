# src — CONTEXT

Implementation modules for AETHER-M002. Key interfaces:

- `models.build_model(arch, cfg)` constructs every neural candidate; `count_parameters(model)` and `approx_macs_per_position(model, context_len)` support parameter/compute reporting.
- `stream_data.StreamingByteSource` yields document-boundary-safe windows from incremental HTTP byte streams or an offline fixture/custom document iterator, with a bounded shuffle reservoir and JSON-serializable cursor state.
- `cached_data.load_cached_split(...)` is the retained M001-style whole-corpus control; it is not used as the primary M002 streaming path.
- `checkpoints.save_training_checkpoint(...)` writes atomically via a same-directory temporary file and `os.replace`; `save_inference_weights(...)` writes a separate weights-only export; `load_training_checkpoint(...)` validates configuration identity before restoring state.
- `train.py` owns milestones, LR schedule state, validation-triggered best tracking, RNG restoration, and exact stream-cursor resume.
- `infer.py` accepts either checkpoint kind and streams generated text incrementally.

No module calls an external LLM or performs retrieval-based generation. Network access is confined to documented public-domain text endpoints in the streaming fetcher.
