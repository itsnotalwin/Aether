"""Scientific resource accounting: analytical estimates and measurements stay separate."""
from __future__ import annotations

import io
import math
import os
import statistics
import time

import torch


def _sum_tensor(value):
    if torch.is_tensor(value):
        return int(value.detach().sum().item())
    if isinstance(value, (int, float)):
        return int(value)
    return 0


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def state_dict_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.state_dict().values())


def serialized_state_bytes(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.tell()


def touched_parameter_count(model, info):
    if not hasattr(model, "blocks") or "distinct_modules_touched" not in info:
        return parameter_count(model)
    touched = info["distinct_modules_touched"].any(0).tolist()
    total = parameter_count(model)
    untouched = 0
    for use, block in zip(touched, model.blocks):
        if not use:
            untouched += sum(p.numel() for p in block.parameters())
    return total - untouched


def _linear_macs(module):
    if isinstance(module, torch.nn.Linear):
        return module.in_features * module.out_features
    if isinstance(module, torch.nn.Sequential):
        return sum(_linear_macs(m) for m in module)
    return 0


def analytical_accounting(model, info, batch_size, sequence_length, num_classes,
                          training=False, backward_multiplier=3.0):
    """Estimate known MACs, not a profiler result.

    A GRUCell transition is estimated as 6*width^2 multiply-accumulates. Embedding
    gathers, elementwise nonlinearities and attention projections are excluded unless
    separately listed. Training multiplies forward known MACs by a documented 3x
    forward+backward heuristic; this is not measured FLOPs.
    """
    width = model.width
    expert_evals = _sum_tensor(info.get("expert_evaluations"))
    recurrent_updates = _sum_tensor(info.get("recurrent_updates", info.get("expert_evaluations")))
    transition_macs = expert_evals * 6 * width * width
    router_macs = 0
    if hasattr(model, "router") and model.router is not None:
        evaluations = batch_size * sequence_length * model.hops
        projection = _linear_macs(model.router_projection)
        router_macs = evaluations * (projection + _linear_macs(model.router))
    head_macs = batch_size * width * num_classes
    known_forward = transition_macs + router_macs + head_macs
    result = {
        "estimate_version": "r1e4-analytical-v1",
        "stored_parameters": parameter_count(model),
        "distinct_parameters_touched": touched_parameter_count(model, info),
        "expert_evaluations": expert_evals,
        "recurrent_updates": recurrent_updates,
        "router_evaluations": batch_size * sequence_length * model.hops if router_macs else 0,
        "gru_transition_macs": transition_macs,
        "router_macs": router_macs,
        "head_macs": head_macs,
        "known_forward_macs": known_forward,
        "uncounted": ["embedding gathers", "elementwise operations", "softmax/attention",
                      "loss", "optimizer", "memory movement"],
        "measurement_type": "analytical_estimate",
    }
    if training:
        result["dense_training_forward_macs"] = known_forward
        result["estimated_dense_training_macs_with_backward"] = known_forward * backward_multiplier
        result["backward_multiplier"] = backward_multiplier
    return result


def measure_latency(callable_, warmup=10, iterations=50, batch_size=1):
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be nonnegative and iterations positive")
    with torch.no_grad():
        for _ in range(warmup):
            callable_()
        samples = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            callable_()
            samples.append((time.perf_counter_ns() - start) / 1e6)
    ordered = sorted(samples)

    def percentile(p):
        position = (len(ordered) - 1) * p
        lo, hi = math.floor(position), math.ceil(position)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)

    return {"measurement_type": "wall_clock", "batch_size": batch_size,
            "warmup_iterations": warmup, "measured_iterations": iterations,
            "latency_ms_samples": samples, "latency_ms_mean": statistics.fmean(samples),
            "latency_ms_sd": statistics.stdev(samples) if len(samples) > 1 else 0.0,
            "latency_ms_median": ordered[len(ordered)//2] if len(ordered) % 2 else
                (ordered[len(ordered)//2-1] + ordered[len(ordered)//2]) / 2,
            "latency_ms_p95": percentile(.95), "latency_ms_p99": percentile(.99),
            "latency_ms_min": ordered[0], "latency_ms_max": ordered[-1]}


def process_memory():
    """Return current/peak process memory; unsupported values are None, never fake zero."""
    result = {"measurement_type": "process_memory", "rss_bytes": None,
              "peak_rss_bytes": None, "source": None}
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory = process.memory_info()
        result.update(rss_bytes=int(memory.rss), source="psutil")
        if hasattr(memory, "peak_wset"):
            result["peak_rss_bytes"] = int(memory.peak_wset)
        elif os.name != "nt":
            import resource
            result["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        return result
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            result.update(rss_bytes=int(counters.WorkingSetSize),
                          peak_rss_bytes=int(counters.PeakWorkingSetSize), source="windows_psapi")
    return result


def torch_profiler(callable_):
    """Optional measured CPU profiler summary, deliberately separate from MAC estimates."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        callable_()
    events = profile.key_averages()
    return {"measurement_type": "torch_profiler",
            "cpu_time_total_us": sum(e.self_device_time_total for e in events),
            "operators": [{"name": e.key, "count": e.count,
                           "self_cpu_time_total_us": e.self_device_time_total}
                          for e in sorted(events, key=lambda e: e.self_device_time_total, reverse=True)[:20]]}
