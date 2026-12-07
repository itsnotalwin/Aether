"""Executable R1.E4 training/evaluation pipeline (Gate A).

Determinism contract (single CPU thread):
- Model init uses the global torch RNG under a saved/restored state, seeded by
  config["seed"], so building a model does not perturb the caller's RNG stream.
- Training data comes from an independent torch.Generator seeded seed+10000.
  Its state is persisted in checkpoints (runner.save_checkpoint) together with
  a private random.Random(seed) instance, so resume is exact.
- Evaluation uses a disjoint generator seeded seed+90000 and never touches the
  training generator or the global RNG (except 'random' routing at inference,
  which is a documented global-RNG consumer).
- Curriculum: length(step) = base + (step % cycle), frozen in the config.

CLI example (from repo root):
  py -3 experiments/r1e4/src/train.py --architecture gru --task perm_s3 --steps 400
  py -3 experiments/r1e4/src/train.py --architecture gru --task perm_s3 --overfit
"""
from __future__ import annotations

import argparse
import json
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

DATA_SEED_OFFSET = 10000
EVAL_SEED_OFFSET = 90000
CURRICULUM_BASE = 4
CURRICULUM_CYCLE = 5
EVALUATION_PROTOCOL = "r1e4-eval-v1"


def _routing_policy(architecture):
    table = {
        "learned_soft_soft": {"train": "soft", "inference": "soft", "router": "token_state"},
        "learned_hard_hard": {"train": "hard", "inference": "hard", "router": "token_state"},
        "learned_soft_hard": {"train": "soft", "inference": "hard", "router": "token_state"},
        "fixed": {"train": "hard", "inference": "hard", "router": "none"},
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


def _build_seeded(architecture, spec, seed, width, modules, hops):
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        return build_model(architecture, spec, width=width, modules=modules, hops=hops)
    finally:
        torch.set_rng_state(saved)


@torch.no_grad()
def evaluate(model, task_name, n, length, seed):
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    correct, seen = 0, 0
    while seen < n:
        take = min(256, n - seen)
        x, y = generate(task_name, take, length, gen, split="eval")
        logits, _info = model(x)
        correct += int((logits.argmax(-1) == y).sum().item())
        seen += take
    return {"accuracy": correct / max(1, n), "examples": int(n),
            "length": int(length), "data_seed": int(seed)}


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
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    step0 = 0
    if resume_from is not None:
        step0 = load_checkpoint(resume_from, config, model, optimizer,
                                data_generator=data_gen, python_rng=py_rng)
    end = config["steps"] if max_steps_this_call is None else min(
        config["steps"], step0 + max_steps_this_call)
    curriculum = config.get("training", {}).get("curriculum", {})
    eval_cfg = config.get("evaluation", {})
    eval_length = eval_cfg.get("length", 8)

    losses = []
    started = time.perf_counter()
    for step in range(step0, end):
        length = _curriculum_length(step, curriculum, eval_length)
        x, y = generate(config["task"], config["batch_size"], length,
                        data_gen, split="train")
        model.train()
        logits, _info = model(x)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.detach()))
        if checkpoint_path and checkpoint_every and (step + 1) % checkpoint_every == 0:
            save_checkpoint(checkpoint_path, config, model, optimizer, step + 1,
                            data_generator=data_gen, python_rng=py_rng)
    train_seconds = time.perf_counter() - started
    if checkpoint_path and (max_steps_this_call is not None or end == config["steps"]):
        save_checkpoint(checkpoint_path, config, model, optimizer, end,
                        data_generator=data_gen, python_rng=py_rng)

    eval_block = evaluate(model, config["task"], eval_cfg.get("examples", 1024),
                          eval_length, eval_cfg.get("data_seed", seed + EVAL_SEED_OFFSET))
    # Analytical accounting from one eval forward (estimates, not measurements).
    analytical = None
    try:
        probe_gen = torch.Generator().manual_seed(seed + EVAL_SEED_OFFSET)
        probe_x, _probe_y = generate(config["task"], config["batch_size"],
                                     eval_length, probe_gen, split="eval")
        model.eval()
        with torch.no_grad():
            _logits, info = model(probe_x)
        analytical = analytical_accounting(model, info, config["batch_size"],
                                           eval_length, spec.num_classes,
                                           training=True)
    except Exception:
        analytical = None
    latency = None
    try:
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
               "train_seconds": train_seconds,
               "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None,
               "loss_trace": losses[::stride],
               "parameters": total_params(model),
               "steps_completed": int(end), "resumed_from_step": int(step0)}
    resources = {"train_seconds": train_seconds, "parameters": total_params(model),
                 "memory": memory, "latency": latency, "analytical": analytical,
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
    parser.add_argument("--overfit", action="store_true",
                        help="run the tiny-batch overfit gate instead of training")
    args = parser.parse_args(argv)
    if args.overfit:
        result = overfit_check(task_name=args.task, architecture=args.architecture,
                               seed=args.seed, width=args.width,
                               modules=args.modules, hops=args.hops)
        print(json.dumps(result, indent=1, sort_keys=True))
        return result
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
