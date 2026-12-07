import sys, time
sys.path.insert(0, r"C:\\Users\\Operations 3\\Music\\aether\\aether-x-001\\experiments\\aether-x001\\src")
import numpy as np, torch
torch.set_num_threads(1)
from tasks import make_task
from systems import NeuralSystem
from evaluate import build_testset, eval_system

t = make_task("perm32")
ts = build_testset(t, lengths=(1,4,8,16,32,64,128), n_per_length=128)
for steps in [400, 1000, 2000]:
    s = NeuralSystem(t, "shared", d=16, seed=0)
    t0=time.time(); s.train(steps=steps, seed=0); dt=time.time()-t0
    # output error per module
    errs=[]; mses=[]
    for k,m in enumerate(s.modules):
        with torch.no_grad():
            x=torch.tensor(s.codecs_in[k],dtype=torch.float32); y=m(x).numpy()
        tgt=s.codecs_out[k][t.ops_array()[k]]
        errs.append(float(np.linalg.norm(y-tgt,axis=1).mean()))
        mses.append(float(np.mean((y-tgt)**2)))
    ma=s.module_accuracy()
    ra=eval_system(s, ts)
    rs=eval_system(s, ts, snap=True)
    print("steps",steps,"train_s",round(dt,1),"mse",round(float(np.mean(mses)),6),"out_err",round(float(np.mean(errs)),4),"modacc",round(float(np.mean(ma)),4))
    print("  analog", {k:round(v["acc"],3) for k,v in ra.items()})
    print("  snap  ", {k:round(v["acc"],3) for k,v in rs.items()})
    print("  hop32 analog", [round(v,3) for v in ra["32"]["hop_acc"][::4]])
