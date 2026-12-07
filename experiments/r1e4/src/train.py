"""Executable R1.E4 training/evaluation pipeline (Gate A + Stage C v2).

Determinism contract (single CPU thread):
- Model init uses the global torch RNG under a saved/restored state, seeded by
  config["seed"], so building a model does not perturb the caller's RNG stream.
- Training data comes from an independent torch.Generator seeded seed+10000;
  its state is persisted in checkpoints together with a private
  random.Random(seed) instance, so resume is exact.
- Stochastic routing (architecture 'random') draws from a dedicated generator
  seeded seed+20000 attached to the model; its state is persisted in
  checkpoints (routing_generator_state) and restored on resume, so interrupted
  random-routing runs resume bitwise.
- Evaluation uses disjoint per-length generators (seed+90000+length*1000)
  and a private routing generator (seed+80000+length*1000) attached only for
  the eval block; the training routing RNG state is restored afterwards, so
  evaluation can never perturb subsequent training.
- Curriculum: length(step) = base + (step % cycle), frozen in the config.
- Any non-finite training loss raises NonFiniteLoss; run_one records the run
  as failed, never completed. Per-run checkpoints are written atomically.

CLI example (from repo root):
  py -3 experiments/r1e4/src/train.py --architecture gru --task perm_s3 --steps 400
  py -3 experiments/r1e4/src/train.py --architecture gru --task perm_s3 --overfit
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models import build_model, total_params
from resources import (analytical_accounting, measure_latency, process_memory,
                       state_dict_bytes)
from runner import (ResultStore, load_checkpoint, run_one, save_checkpoint,
                    source_digest)
from tasks import generate, get_task
from verification import baseline_accuracies, eval_seed

DATA_SEED_OFFSET = 10000
ROUTING_SEED_OFFSET = 20000
EVAL_SEED_OFFSET = 90000
EVAL_ROUTING_SEED_OFFSET = 80000
CURRICULUM_BASE = 4
CURRICULUM_CYCLE = 5
EVALUATION_PROTOCOL = "r1e4-eval-v1"
STAGE_C_LENGTHS = (8, 16, 32, 64, 128)


class NonFiniteLoss(RuntimeError):
    """Raised on any non-finite training loss; run_one records it as failed."""


def _routing_policy(architecture):
    table = {
        "learned_soft_soft": {"train": "soft", "inference": "soft", "router": "token_state"},
        "learned_hard_hard": {"train": "hard", "inference": "hard", "router": "token_state"},
        "learned_soft_hard": {"train": "soft", "inference": "hard", "router": "token_state"},
        "fixed": {"train": "hard", "inference": "hard", "router": "none"},
        "uniform_dense": {"train": "soft", "inference": "soft", "router": "none"},
        "random": {"train": "hard", "inference": "hard", "router": "none"},
        "deterministic": {"train": "hard", "inference": "hard", "router": "none"},
    }
    return table.get(architecture, {"train": "none", "inference": "none", "router": "none"})


def _default_hops(architecture, hops):
    if hops is not None:
        return hops
    return {"tied1": 1, "tied2": 2}.get(architecture, 2)


def make_config(architecture, task, seed, width=16, modules=4, hops=None, steps=400,
                lr=0.003, batch_size=32, eval_examples=1024, eval_length=8,
                source_commit="unknown", curriculum=None):
    spec = get_task(task)
    return {
        "architecture": architecture,
        "task": task,
        "task_version": spec.version,
        "source_commit": source_commit,
        "source_digest": source_digest(),
        "seed": int(seed),
        "width": int(width),
        "modules": int(modules),
        "hops": int(_default_hops(architecture, hops)),
        "steps": int(steps),
        "learning_rate": float(lr),
        "batch_size": int(batch_size),
        "routing_policy": _routing_policy(architecture),
        "quantization": {"name": "none"},
        "failure": {"policy": "abstain", "mode": "none"},
        "evaluation_protocol_version": EVALUATION_PROTOCOL,
        "evaluation": {"examples": int(eval_examples), "length": int(eval_length),
                       "data_seed": int(seed) + EVAL_SEED_OFFSET},
        "training": {
            "curriculum": curriculum or {"type": "cyclic_length",
                                         "base": CURRICULUM_BASE,
                                         "cycle": CURRICULUM_CYCLE},
            "data_seed_offset": DATA_SEED_OFFSET,
            "optimizer": "adamw",
            "cpu_threads": 1,
        },
    }


def make_screen_config(architecture, task, seed, source_commit="unknown"):
    """Frozen Stage C v2 screening config (protocol stage-c-screening-v2).

    Width 16, modules 4, hops 2 (tied1=1), 400 steps, batch 32, lr 0.003,
    AdamW, cyclic lengths 4-8. Evaluation: 1024 paired examples at lengths
    8/16/32/64/128. The width-16 GRU is a same-width baseline, NOT
    parameter-matched (correction recorded in stage-c-screening-v2.json).
    """
    cfg = make_config(architecture, task, seed, width=16, modules=4, hops=2,
                      steps=400, lr=0.003, batch_size=32,
                      eval_examples=1024, eval_length=8,
                      source_commit=source_commit)
    cfg["evaluation"] = {
        "examples_per_length": 1024,
        "examples": 1024,
        "length": 8,
        "lengths": list(STAGE_C_LENGTHS),
        "protocol": EVALUATION_PROTOCOL,
        "screening_protocol": "stage-c-screening-v2",
        "data_seed_by_length": {str(L): int(seed) + EVAL_SEED_OFFSET + int(L) * 1000
                                  for L in STAGE_C_LENGTHS},
    }
    cfg["training"]["routing_seed_offset"] = ROUTING_SEED_OFFSET
    return cfg


STAGE_D_BUDGETS = (400, 800, 1600)
# condition -> (architecture, width, modules, hops); width-33 controls are
# parameter-matched to the 7492-param learned model (7507, +0.2%), NOT
# computation-matched (recorded in stage-d-budget-v1.json).
STAGE_D_CONDITIONS = {
    "gru16": ("gru", 16, 4, 2),
    "gru_pm": ("gru", 33, 4, 2),
    "tied2_16": ("tied2", 16, 4, 2),
    "tied2_pm": ("tied2", 33, 4, 2),
    "fixed": ("fixed", 16, 4, 2),
    "learned_soft_soft": ("learned_soft_soft", 16, 4, 2),
    "learned_hard_hard": ("learned_hard_hard", 16, 4, 2),
    "uniform_dense": ("uniform_dense", 16, 4, 2),
}


def make_budget_config(condition, seed, source_commit="unknown"):
    """Frozen Stage D config (protocol stage-d-budget-v1).

    One continuous 1600-step trajectory per (condition, seed), evaluated at
    budget checkpoints 400/800/1600 along the trajectory. The
    learned_soft_soft trajectory is additionally evaluated under hard top-1
    inference at every checkpoint (eval-time override only).
    """
    architecture, width, modules, hops = STAGE_D_CONDITIONS[condition]
    cfg = make_config(architecture, "registers2", seed, width=width,
                      modules=modules, hops=hops, steps=1600, lr=0.003,
                      batch_size=32, eval_examples=1024, eval_length=8,
                      source_commit=source_commit)
    cfg["condition"] = condition
    cfg["evaluation"] = {
        "examples_per_length": 1024,
        "examples": 1024,
        "length": 8,
        "lengths": list(STAGE_C_LENGTHS),
        "protocol": EVALUATION_PROTOCOL,
        "budget_protocol": "stage-d-budget-v1",
        "budget_checkpoints": list(STAGE_D_BUDGETS),
        "data_seed_by_length": {str(L): int(seed) + EVAL_SEED_OFFSET + int(L) * 1000
                                  for L in STAGE_C_LENGTHS},
    }
    cfg["training"]["routing_seed_offset"] = ROUTING_SEED_OFFSET
    cfg["training"]["budget_checkpoints"] = list(STAGE_D_BUDGETS)
    return cfg


def _build_seeded(architecture, spec, seed, width, modules, hops):
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        return build_model(architecture, spec, width=width, modules=modules, hops=hops)
    finally:
        torch.set_rng_state(saved)


def _swap_routing_generator(model, seed, length):
    """Attach a private eval routing generator; return (prev_gen, prev_state).

    For PRRT models (set_routing_generator). The training routing generator
    object is re-attached and its state restored by _restore_routing_generator,
    so evaluation never perturbs the training stream.
    """
    if not hasattr(model, "set_routing_generator"):
        return None, None
    prev_gen = getattr(model, "routing_generator", None)
    prev_state = prev_gen.get_state() if prev_gen is not None else None
    eval_gen = torch.Generator().manual_seed(
        int(seed) + EVAL_ROUTING_SEED_OFFSET + int(length) * 1000)
    model.set_routing_generator(eval_gen)
    return prev_gen, prev_state


def _restore_routing_generator(model, prev_gen, prev_state):
    if not hasattr(model, "set_routing_generator"):
        return
    if prev_gen is not None and prev_state is not None:
        prev_gen.set_state(prev_state)
    model.set_routing_generator(prev_gen)


@torch.no_grad()
def evaluate(model, task_name, n, length, seed, routing_seed=None,
             num_classes=None, return_counts=False, routing_override=None):
    """Evaluate on paired data (seed) with a private routing generator.

    When routing_seed is given, a dedicated generator is attached for the
    eval block and the previous generator/state is restored afterwards.
    Returns accuracy dict; with return_counts also per-class counts and the
    measured inference-mode expert invocations summed over the eval set.
    """
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    prev_gen = prev_state = None
    swapped = False
    if routing_seed is not None and hasattr(model, "set_routing_generator"):
        prev_gen = getattr(model, "routing_generator", None)
        prev_state = prev_gen.get_state() if prev_gen is not None else None
        model.set_routing_generator(
            torch.Generator().manual_seed(int(routing_seed)))
        swapped = True
    try:
        correct, seen = 0, 0
        per_class_correct, per_class_seen = {}, {}
        invocations = 0
        while seen < n:
            take = min(256, n - seen)
            x, y = generate(task_name, take, length, gen, split="eval")
            if routing_override is not None and hasattr(model, "inference_routing"):
                logits, info = model(x, routing=routing_override)
            else:
                logits, info = model(x)
            pred = logits.argmax(-1)
            correct += int((pred == y).sum().item())
            if return_counts:
                ev = info.get("expert_evaluations")
                if torch.is_tensor(ev):
                    invocations += int(ev.sum().item())
                for c in range(int(num_classes or 0)):
                    mask = y == c
                    per_class_seen[c] = per_class_seen.get(c, 0) + int(mask.sum())
                    per_class_correct[c] = (per_class_correct.get(c, 0)
                                            + int((pred[mask] == c).sum()))
            seen += take
    finally:
        if swapped:
            if prev_state is not None and prev_gen is not None:
                prev_gen.set_state(prev_state)
            model.set_routing_generator(prev_gen)
    result = {"accuracy": correct / max(1, n), "examples": int(n),
              "length": int(length), "data_seed": int(seed)}
    if return_counts:
        result["per_class_accuracy"] = {
            str(c): (per_class_correct.get(c, 0) / per_class_seen[c]
                     if per_class_seen.get(c, 0) else 0.0)
            for c in range(int(num_classes or 0))}
        result["per_class_n"] = {str(c): int(per_class_seen.get(c, 0))
                                  for c in range(int(num_classes or 0))}
        result["expert_invocations_inference_total"] = int(invocations)
    return result


def overfit_check(task_name="perm_s3", architecture="gru", seed=0, width=16,
                  modules=4, hops=None, steps=300, lr=0.005, length=4):
    """Tiny-batch overfit gate: one fixed batch of 8 must be fit near-perfectly."""
    torch.set_num_threads(1)
    spec = get_task(task_name)
    model = _build_seeded(architecture, spec, seed, width, modules,
                          _default_hops(architecture, hops))
    batch_gen = torch.Generator().manual_seed(seed + 777)
    x, y = generate(task_name, 8, length, batch_gen, split="train")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses, first_acc = [], None
    for step in range(steps):
        logits, _info = model(x)
        if step == 0:
            first_acc = float((logits.argmax(-1) == y).to(torch.float64).mean())
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        final_acc = float((model(x)[0].argmax(-1) == y).to(torch.float64).mean())
    return {"task": task_name, "architecture": architecture, "steps": int(steps),
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "initial_accuracy": first_acc, "final_accuracy": final_acc,
            "batch_size": 8, "length": int(length), "seed": int(seed)}


def _curriculum_length(step, curriculum, fallback):
    if curriculum.get("type") == "cyclic_length":
        return int(curriculum["base"]) + (step % int(curriculum["cycle"]))
    return int(fallback)


def train_run(config, store_root=None, checkpoint_path=None, resume_from=None,
              checkpoint_every=None, max_steps_this_call=None):
    """Train one canonical config; returns {metrics, resources} for runner.run_one.

    max_steps_this_call bounds this invocation (used to demonstrate exact
    resume); checkpoints are saved periodically and at exit when bounded.
    """
    torch.set_num_threads(1)
    seed = config["seed"]
    spec = get_task(config["task"])
    model = _build_seeded(config["architecture"], spec, seed, config["width"],
                          config["modules"], config["hops"])
    py_rng = random.Random(seed)
    data_gen = torch.Generator().manual_seed(seed + DATA_SEED_OFFSET)
    routing_gen = torch.Generator().manual_seed(seed + ROUTING_SEED_OFFSET)
    if hasattr(model, "set_routing_generator"):
        model.set_routing_generator(routing_gen)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    step0 = 0
    if resume_from is not None:
        step0 = load_checkpoint(resume_from, config, model, optimizer,
                                data_generator=data_gen, python_rng=py_rng,
                                routing_generator=routing_gen)
    end = config["steps"] if max_steps_this_call is None else min(
        config["steps"], step0 + max_steps_this_call)
    curriculum = config.get("training", {}).get("curriculum", {})
    eval_cfg = config.get("evaluation", {})
    eval_length = eval_cfg.get("length", 8)

    losses = []
    train_invocations = 0
    budget_checkpoints = sorted(
        int(b) for b in config.get("training", {}).get("budget_checkpoints", []))
    budget_evals = {}
    started = time.perf_counter()
    for step in range(step0, end):
        length = _curriculum_length(step, curriculum, eval_length)
        x, y = generate(config["task"], config["batch_size"], length,
                        data_gen, split="train")
        model.train()
        logits, _info = model(x)
        loss = F.cross_entropy(logits, y)
        loss_value = float(loss.detach())
        if not math.isfinite(loss_value):
            raise NonFiniteLoss(
                f"non-finite loss {loss_value!r} at step {step} "
                f"(architecture={config['architecture']}, task={config['task']}, seed={seed})")
        if torch.is_tensor(_info.get("expert_evaluations")):
            train_invocations += int(_info["expert_evaluations"].sum().item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) in budget_checkpoints and (step + 1) < end:
            # Stage D budget checkpoint: evaluate the live model in place.
            # evaluate() swaps/restores the routing generator and sets
            # model.eval(); the loop re-enters model.train() next step, so the
            # training trajectory (data/routing streams) is unperturbed.
            _lens = eval_cfg.get("lengths") or [eval_length]
            _ex = int(eval_cfg.get("examples_per_length",
                                   eval_cfg.get("examples", 1024)))
            _blk = {}
            for _L in _lens:
                _blk[str(int(_L))] = evaluate(
                    model, config["task"], _ex, int(_L), eval_seed(seed, int(_L)),
                    routing_seed=seed + EVAL_ROUTING_SEED_OFFSET + int(_L) * 1000,
                    num_classes=spec.num_classes, return_counts=True)
            _entry = {"eval_by_length": _blk,
                      "expert_invocations_inference_total": int(sum(
                          b.get("expert_invocations_inference_total", 0)
                          for b in _blk.values()))}
            if config.get("condition") == "learned_soft_soft":
                _hblk = {}
                for _L in _lens:
                    _hblk[str(int(_L))] = evaluate(
                        model, config["task"], _ex, int(_L),
                        eval_seed(seed, int(_L)),
                        routing_seed=seed + EVAL_ROUTING_SEED_OFFSET + int(_L) * 1000,
                        num_classes=spec.num_classes, return_counts=True,
                        routing_override="hard")
                _entry["hard_inference_by_length"] = _hblk
                _entry["hard_inference_invocations_total"] = int(sum(
                    b.get("expert_invocations_inference_total", 0)
                    for b in _hblk.values()))
            budget_evals[str(step + 1)] = _entry
        if checkpoint_path and checkpoint_every and (step + 1) % checkpoint_every == 0:
            save_checkpoint(checkpoint_path, config, model, optimizer, step + 1,
                            data_generator=data_gen, python_rng=py_rng,
                            routing_generator=routing_gen)
    train_seconds = time.perf_counter() - started
    if checkpoint_path and (max_steps_this_call is not None or end == config["steps"]):
        save_checkpoint(checkpoint_path, config, model, optimizer, end,
                        data_generator=data_gen, python_rng=py_rng,
                        routing_generator=routing_gen)

    # --- Evaluation: paired lengths 8/16/32/64/128 (Stage C v2) -------------
    lengths = eval_cfg.get("lengths") or [eval_length]
    examples = int(eval_cfg.get("examples_per_length", eval_cfg.get("examples", 1024)))
    eval_by_length = {}
    inference_invocations = 0
    for L in lengths:
        block = evaluate(
            model, config["task"], examples, int(L), eval_seed(seed, int(L)),
            routing_seed=seed + EVAL_ROUTING_SEED_OFFSET + int(L) * 1000,
            num_classes=spec.num_classes, return_counts=True)
        eval_by_length[str(int(L))] = block
        inference_invocations += int(block.get("expert_invocations_inference_total", 0))
    eval_block = eval_by_length.get(str(int(eval_length))) or next(iter(eval_by_length.values()))
    baselines = baseline_accuracies(config["task"], seed, lengths, n=examples)
    hard_inference_by_length = None
    if config.get("condition") == "learned_soft_soft":
        # Stage D: same trained parameters evaluated under hard top-1
        # inference (override on the eval pass only; no extra training).
        hard_inference_by_length = {}
        for L in lengths:
            hard_inference_by_length[str(int(L))] = evaluate(
                model, config["task"], examples, int(L), eval_seed(seed, int(L)),
                routing_seed=seed + EVAL_ROUTING_SEED_OFFSET + int(L) * 1000,
                num_classes=spec.num_classes, return_counts=True,
                routing_override="hard")
        budget_evals[str(int(end))] = {
            "eval_by_length": eval_by_length,
            "expert_invocations_inference_total": int(inference_invocations),
            "hard_inference_by_length": hard_inference_by_length,
            "hard_inference_invocations_total": int(sum(
                b.get("expert_invocations_inference_total", 0)
                for b in hard_inference_by_length.values())),
        }
    elif budget_checkpoints:
        budget_evals[str(int(end))] = {
            "eval_by_length": eval_by_length,
            "expert_invocations_inference_total": int(inference_invocations),
        }

    # --- Resource accounting: measured invocations + split MACs ------------
    # Probe at eval_length with training=True and training=False separately.
    # Dense soft/hard-STE training MACs are NEVER estimated from sparse
    # inference counts. Routing generator is swapped to a private probe one
    # and restored, so probes cannot perturb training RNG either.
    analytical = {"training": None, "inference": None}
    probe_x = None
    try:
        probe_gen = torch.Generator().manual_seed(seed + EVAL_SEED_OFFSET)
        probe_x, _probe_y = generate(config["task"], config["batch_size"],
                                     eval_length, probe_gen, split="eval")
        prev_gen = getattr(model, "routing_generator", None) if hasattr(model, "set_routing_generator") else None
        prev_state = prev_gen.get_state() if prev_gen is not None else None
        if hasattr(model, "set_routing_generator"):
            model.set_routing_generator(torch.Generator().manual_seed(seed + EVAL_ROUTING_SEED_OFFSET))
        try:
            model.train()
            with torch.no_grad():
                _logits_tr, info_tr = model(probe_x)
            analytical["training"] = analytical_accounting(
                model, info_tr, config["batch_size"], eval_length,
                spec.num_classes, training=True)
            model.eval()
            with torch.no_grad():
                _logits_inf, info_inf = model(probe_x)
            analytical["inference"] = analytical_accounting(
                model, info_inf, config["batch_size"], eval_length,
                spec.num_classes, training=False)
        finally:
            if hasattr(model, "set_routing_generator"):
                if prev_state is not None and prev_gen is not None:
                    prev_gen.set_state(prev_state)
                model.set_routing_generator(prev_gen)
    except Exception:
        analytical = {"training": None, "inference": None}
    latency = None
    try:
        if probe_x is not None:
            model.eval()
            latency = measure_latency(lambda: model(probe_x), warmup=1, iterations=3,
                                      batch_size=config["batch_size"])
    except Exception:
        latency = None
    try:
        memory = process_memory()
    except Exception:
        memory = None
    stride = max(1, max(1, len(losses)) // 200)
    metrics = {"accuracy": eval_block["accuracy"], "eval": eval_block,
               "eval_by_length": eval_by_length, "baselines": baselines,
               "budgets": budget_evals,
               "hard_inference_by_length": hard_inference_by_length,
               "train_seconds": train_seconds,
               "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None,
               "loss_trace": losses[::stride],
               "parameters": total_params(model),
               "steps_completed": int(end), "resumed_from_step": int(step0),
               "expert_invocations_training_total": int(train_invocations),
               "expert_invocations_inference_total": int(inference_invocations)}
    resources = {"train_seconds": train_seconds, "parameters": total_params(model),
                 "memory": memory, "latency": latency, "analytical": analytical,
                 "expert_invocations_training": int(train_invocations),
                 "expert_invocations_inference": int(inference_invocations),
                 "state_dict_bytes": state_dict_bytes(model),
                 "torch_threads": 1, "device": "cpu"}
    if store_root is not None:
        ResultStore(store_root).save(config, "completed", metrics, resources)
    return {"metrics": metrics, "resources": resources}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="R1.E4 training/evaluation pipeline. Paths are interpreted "
                    "relative to the current working directory (run from repo root).")
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--modules", type=int, default=4)
    parser.add_argument("--hops", type=int, default=None)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-examples", type=int, default=1024)
    parser.add_argument("--eval-length", type=int, default=8)
    parser.add_argument("--source-commit", default="unknown")
    parser.add_argument("--results", default="experiments/r1e4/results/raw")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--screen", action="store_true",
                        help="use the frozen Stage C v2 screening config "
                             "(width 16, 400 steps, paired lengths 8-128)")
    parser.add_argument("--overfit", action="store_true",
                        help="run the tiny-batch overfit gate instead of training")
    args = parser.parse_args(argv)
    if args.overfit:
        result = overfit_check(task_name=args.task, architecture=args.architecture,
                               seed=args.seed, width=args.width,
                               modules=args.modules, hops=args.hops)
        print(json.dumps(result, indent=1, sort_keys=True))
        return result
    if args.screen:
        config = make_screen_config(args.architecture, args.task, args.seed,
                                    source_commit=args.source_commit)
    else:
        config = make_config(args.architecture, args.task, args.seed, width=args.width,
                             modules=args.modules, hops=args.hops, steps=args.steps,
                             lr=args.lr, batch_size=args.batch_size,
                             eval_examples=args.eval_examples,
                             eval_length=args.eval_length,
                             source_commit=args.source_commit)

    def work(c):
        return train_run(c, checkpoint_path=args.checkpoint,
                         resume_from=args.resume,
                         checkpoint_every=args.checkpoint_every)

    record = run_one(config, work, ResultStore(args.results))
    print(json.dumps({"run_id": record["run_id"], "status": record["status"],
                      "metrics": record["metrics"]}, indent=1, sort_keys=True))
    return record


if __name__ == "__main__":
    main()
