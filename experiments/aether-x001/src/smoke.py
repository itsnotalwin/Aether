import sys, time, json
sys.path.insert(0, r"C:\\Users\\Operations 3\\Music\\aether\\aether-x-001\\experiments\\aether-x001\\src")
import numpy as np, torch
torch.set_num_threads(1)
from tasks import make_task
from systems import NeuralSystem
from models import JointModel
from evaluate import build_testset, eval_system, eval_joint, joint_module_accuracy
from train import train_joint
from tasks import sample_programs_mixed

t = make_task("perm32")
print("task ok", t.n_states, t.n_ops)
ts = build_testset(t, lengths=(1,4,8,16), n_per_length=64)
for mode in ["shared", "private_random", "private_frame"]:
    s = NeuralSystem(t, mode, d=16, seed=0)
    t0=time.time(); s.train(steps=400, seed=0); dt=time.time()-t0
    ma = s.module_accuracy()
    r = eval_system(s, ts)
    print(mode, "train_s", round(dt,1), "modacc", round(float(np.mean(ma)),3),
          "acc", {k: round(v["acc"],3) for k,v in r.items()})
# joint
rng = np.random.default_rng(1)
P, L = sample_programs_mixed(rng, 20000, 8, t.n_ops)
starts = rng.integers(0, t.n_states, size=20000)
targets = t.solve_padded(starts, P, L)
m = JointModel(t.n_states, 16, t.n_ops, 128)
t0=time.time(); info = train_joint(m, t, torch.tensor(P), torch.tensor(starts), torch.tensor(L), torch.tensor(targets), steps=300, batch=64, seed=0); dt=time.time()-t0
print("joint train_s", round(dt,1), info)
print("joint modacc", joint_module_accuracy(m, t))
r = eval_joint(m, t, ts)
print("joint acc", {k: round(v["acc"],3) for k,v in r.items()})
print("params", {"sys": NeuralSystem(t,"shared",16,seed=0).n_params, "joint": m.n_params()})
