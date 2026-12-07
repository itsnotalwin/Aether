import sys, time
sys.path.insert(0, r"C:\\Users\\Operations 3\\Music\\aether\\aether-x-001\\experiments\\aether-x001\\src")
import numpy as np, torch
torch.set_num_threads(1)
from tasks import make_task, sample_programs_mixed
from models import JointModel
from evaluate import build_testset, eval_joint, joint_module_accuracy
from train import train_joint

t = make_task("perm32")
ts = build_testset(t, lengths=(1,4,8,16,32,64,128), n_per_length=128)
rng = np.random.default_rng(123)
POOL=50000
P,L = sample_programs_mixed(rng, POOL, 8, t.n_ops)
starts = rng.integers(0, t.n_states, POOL)
targets = t.solve_padded(starts, P, L)
P32,L32 = sample_programs_mixed(rng, 20000, 32, t.n_ops)
s32 = rng.integers(0, t.n_states, 20000)
t32 = t.solve_padded(s32, P32, L32)

for name, (Pp,Ll,ss,tt,steps) in {
    "joint8": (P,L,starts,targets,4000),
    "joint32": (P32,L32,s32,t32,1000),
}.items():
    m = JointModel(t.n_states, 16, t.n_ops, 128)
    t0=time.time()
    info = train_joint(m, t, torch.tensor(Pp), torch.tensor(ss), torch.tensor(Ll), torch.tensor(tt), steps=steps, batch=64, seed=0)
    dt=time.time()-t0
    print(name, "train_s", round(dt,1), info, "params", m.n_params())
    print("  modacc", [round(x,3) for x in joint_module_accuracy(m,t)])
    r = eval_joint(m, t, ts)
    print("  acc", {k:round(v["acc"],3) for k,v in r.items()})
    print("  hop32", [round(x,3) for x in r["32"]["hop_acc"][::4]])
