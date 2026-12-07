import sys, time
sys.path.insert(0, r"C:\\Users\\Operations 3\\Music\\aether\\aether-x-001\\experiments\\aether-x001\\src")
import numpy as np, torch
torch.set_num_threads(1)
from tasks import make_task
from systems import NeuralSystem
from evaluate import build_testset, eval_system
from latent_codecs import nearest_code

t = make_task("perm32")
ts = build_testset(t, lengths=(1,4,8,16,32,64,128), n_per_length=128)

def drift(s, length=128, n=64):
    rng = np.random.default_rng(5)
    progs = rng.integers(0, t.n_ops, (n, length)); starts = rng.integers(0, t.n_states, n)
    x = torch.zeros(n, s.d)
    for k in range(t.n_ops):
        idx = np.where(progs[:,0]==k)[0]
        if idx.size: x[idx] = torch.tensor(s.codecs_in[k][starts[idx]], dtype=torch.float32)
    errs=[]
    for step in range(length):
        new_x = x.clone()
        for k in range(t.n_ops):
            idx = np.where(progs[:,step]==k)[0]
            if idx.size: 
                with torch.no_grad(): new_x[idx] = s.modules[k](x[idx])
        x = new_x
        true = t.solve_batch(starts, progs[:, :step+1])
        tgt = s.canonical[true]
        errs.append(float(np.linalg.norm(x.numpy()-tgt, axis=1).mean()))
    return errs

for noise in [0.0, 0.01, 0.03, 0.1]:
    s = NeuralSystem(t, "shared", d=16, seed=0)
    t0=time.time(); s.train(steps=2000, seed=0, input_noise=noise); dt=time.time()-t0
    ra=eval_system(s, ts); rs=eval_system(s, ts, snap=True)
    dr=drift(s)
    print("noise",noise,"train_s",round(dt,1),"modacc",round(float(np.mean(s.module_accuracy())),4))
    print("  analog", {k:round(v["acc"],3) for k,v in ra.items()})
    print("  snap  ", {k:round(v["acc"],3) for k,v in rs.items()})
    print("  drift@[1,8,32,64,128]", [round(dr[i],6) for i in [0,7,31,63,127]])
