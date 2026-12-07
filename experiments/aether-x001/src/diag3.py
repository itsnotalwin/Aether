import sys, time
sys.path.insert(0, r"C:\\Users\\Operations 3\\Music\\aether\\aether-x-001\\experiments\\aether-x001\\src")
import numpy as np, torch
torch.set_num_threads(1)
from tasks import make_task
from systems import NeuralSystem
from evaluate import build_testset, eval_system
from train import fit_linear_adapter, fit_mlp_adapter
from latent_codecs import nearest_code

t = make_task("perm32")
ts = build_testset(t, lengths=(1,4,8,16,32,64,128), n_per_length=128)

def make_adapters(s, anchors, kind="linear"):
    in_ads, out_ads = [], []
    for k in range(t.n_ops):
        if kind == "linear":
            out_ads.append(fit_linear_adapter(s.codecs_out[k][anchors], s.canonical[anchors]))
            in_ads.append(fit_linear_adapter(s.canonical[anchors], s.codecs_in[k][anchors]))
        else:
            out_ads.append(fit_mlp_adapter(s.codecs_out[k][anchors], s.canonical[anchors], seed=k))
            in_ads.append(fit_mlp_adapter(s.canonical[anchors], s.codecs_in[k][anchors], seed=100+k))
    return {"in": in_ads, "out": out_ads, "canonical": s.canonical}

for mode in ["private_frame", "private_random"]:
    s = NeuralSystem(t, mode, d=16, seed=0)
    s.train(steps=2000, seed=0)
    print(mode, "modacc", round(float(np.mean(s.module_accuracy())),3))
    base = eval_system(s, ts)
    print("  no adapter analog", {k:round(v["acc"],3) for k,v in base.items()})
    for a in [4, 8, 16, 32]:
        rng = np.random.default_rng(42 + a)
        anchors = np.sort(rng.permutation(t.n_states)[:a])
        for kind in ["linear"]:
            ad = make_adapters(s, anchors, kind)
            ra = eval_system(s, ts, adapters=ad)
            rd = eval_system(s, ts, adapters=ad, snap=True)
            # adapter held-out mapping accuracy
            ho = np.setdiff1d(np.arange(t.n_states), anchors)
            accs=[]
            for k in range(t.n_ops):
                with torch.no_grad():
                    yo = ad["out"][k](torch.tensor(s.codecs_out[k][ho], dtype=torch.float32)).numpy()
                    yi = ad["in"][k](torch.tensor(s.canonical[ho], dtype=torch.float32)).numpy()
                accs.append(float(np.mean(nearest_code(s.canonical, yo)==ho)))
                accs.append(float(np.mean(nearest_code(s.codecs_in[k], yi)==ho)))
            print("  a",a,kind,"analog", {k:round(v["acc"],3) for k,v in ra.items()}, "digital", {k:round(v["acc"],3) for k,v in rd.items()}, "holdout_map", round(float(np.mean(accs)),3))
