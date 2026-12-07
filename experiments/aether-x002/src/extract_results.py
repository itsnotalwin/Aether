import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
g1g2 = json.loads((ROOT / "results" / "aggregated" / "g1-g2-summary.json").read_text(encoding="utf-8"))
print("G1G2 gates:", g1g2["gates"])
print("wrong-op diffs seed0:", g1g2["seeds"]["0"]["conditions"]["g2"]["wrong_operation"]["op_differences"])
for s in ("0", "1", "2"):
    g1 = g1g2["seeds"][s]["conditions"]["g1"]
    g2 = g1g2["seeds"][s]["conditions"]["g2"]
    print(f"s{s} G1 disc={g1['discrete']['n_correct']} fp32={g1['fp32']['n_correct']} "
          f"fp32c={g1['fp32_correct']['n_correct']} sym={g1['symbolic']['n_correct']} | "
          f"G2 orig={g2['original']['n_correct']} r1={g2['replace1_same_codebook']['n_correct']} "
          f"r4={g2['replace4_same_codebook']['n_correct']} r8={g2['replace8_same_codebook']['n_correct']} "
          f"diffrej={g2['different_codebook_no_adapter']['n_reject']} "
          f"adapt={g2['different_codebook_with_adapter']['accuracy']} "
          f"wrong={g2['wrong_operation']['n_correct']} hashes={g1g2['seeds'][s]['untouched_hashes_verified']}")
g3 = json.loads((ROOT / "results" / "aggregated" / "g3-summary.json").read_text(encoding="utf-8"))
print("G3 total_seconds:", g3["total_seconds"])
for s in ("0", "1", "2"):
    sb = g3["seeds"][s]
    print(f"seed {s} train={sb['train_seconds']}s payload={sb['payload_bytes_per_hop']} "
          f"overhead={sb['packet_overhead_bytes']} cb_bytes={sb['codebook_bytes_fp32']}")
    for cond in ("fp32", "fp32_correct", "int8", "int4", "discrete"):
        pl = sb["conditions"][cond]["per_length"]
        cells = []
        for L in ("8", "32", "128", "256", "512", "1024"):
            x = pl[L]
            cells.append(f"L{L}: acc={x['final_accuracy']:.2f} hop={x['per_hop_accuracy']:.4f} "
                         f"B={x['transmitted_bytes_mean']:.0f} abst={x['abstain_rate']:.2f} "
                         f"rej={x['reject_program_count']} fe={x['first_error_mean']:.0f}")
        print(f"  {cond:13s} " + " | ".join(cells))
        x = pl["1024"]
        print(f"  {cond:13s} L1024 lat ser={x['ser_s_mean']*1e3:.1f}ms des={x['des_s_mean']*1e3:.1f}ms tot={x['total_s_mean']*1e3:.1f}ms")
