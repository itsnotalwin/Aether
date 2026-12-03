"""R1.E1 exploratory learnability checks; preserves R1.E0."""
import argparse, json, time
from pathlib import Path
import torch
import torch.nn.functional as F
from aether import Model, batch as original_batch, P

TASKS = ('recall', 'state', 'parity')
KINDS = ('mlp', 'tied', 'fixed', 'random', 'learned', 'tied_matched')

def generate(task, n, length, rng):
    t = torch.randint(2, (n,), generator=rng)
    if task == 'recall':
        x = torch.randint(2, (n,length), generator=rng)
        y = torch.where(t == 0, x[:,0], x[:,-1])
    elif task == 'parity':
        x = torch.randint(2, (n,length), generator=rng)
        y = (t+x.sum(1)) % 2
    elif task == 'state':
        # 0 hold, 1 toggle, 2 reset zero, 3 reset one.
        u = torch.randint(10, (n,length), generator=rng)
        x = torch.where(u<4, 0, torch.where(u<8, 1, u-6))
        y = t.clone()
        for op in x.T:
            y = torch.where(op==1, 1-y, torch.where(op>=2, op-2, y))
    else: raise ValueError(task)
    return x,t,y

def reference(task, x, t):
    if task == 'recall': return x[0] if t==0 else x[-1]
    if task == 'parity': return (t+sum(x))%2
    for op in x:
        if op==1: t=1-t
        elif op>=2: t=op-2
    return t

def check_labels():
    rng=torch.Generator().manual_seed(404); checked=0
    for task in TASKS:
        for length in (1,4,8,12,24):
            x,t,y=generate(task,128,length,rng)
            assert y.tolist()==[reference(task,row,i) for row,i in zip(x.tolist(),t.tolist())]
            checked+=len(y)
    for length in (1,4,8,12,24):
        x,t,y=original_batch(128,length,rng,'cpu')
        assert y.tolist()==[sum(v*(-1 if init and i%2 else 1) for i,v in enumerate(row))%P for row,init in zip(x.tolist(),t.tolist())]
        checked+=len(y)
    return checked

def parameters(m): return sum(p.numel() for p in m.parameters())

def make(kind,w,modules,hops):
    if kind!='tied_matched': return Model(kind,w,modules,hops),w
    target=parameters(Model('learned',w,modules,hops))
    def count(k): return 12*k*k+36*k+11
    w=min(range(1,w*modules+1),key=lambda k:abs(count(k)-target))
    model=Model('tied',w,modules,hops)
    assert parameters(model)==count(w)
    return model,w

@torch.no_grad()
def evaluate(m,task,length,seed,drop=0.):
    m.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+900000)
        x,t,y=generate(task,512,length,torch.Generator().manual_seed(seed))
        logits,routes=m(x,t,drop)
        counts=torch.zeros(m.modules,dtype=torch.long)
        for ids in routes: counts+=torch.bincount(ids.cpu(),minlength=m.modules)
        return {'accuracy':float((logits[:,:2].argmax(1)==y).float().mean()),'majority':max(float(y.float().mean()),1-float(y.float().mean())),'route_counts':counts.tolist()}

def overfit(kind):
    torch.manual_seed(1)
    x,t,y=original_batch(16,5,torch.Generator().manual_seed(17),'cpu')
    m=Model(kind,32,4,2); opt=torch.optim.AdamW(m.parameters(),lr=.005)
    for _ in range(300):
        m.train(); logits,_=m(x,t); loss=F.cross_entropy(logits,y)
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        logits,_=m(x,t)
        return {'kind':kind,'accuracy':float((logits.argmax(1)==y).float().mean()),'loss':float(F.cross_entropy(logits,y))}

def run(task,kind,seed,a):
    torch.manual_seed(seed); m,w=make(kind,a.width,a.modules,a.hops)
    rng=torch.Generator().manual_seed(seed+100)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    curve=[]; seconds=0.; milestones={0,min(50,a.steps),min(150,a.steps),a.steps}
    for step in range(a.steps+1):
        if step in milestones:
            curve.append({'step':step,'id':evaluate(m,task,8,100000+seed),'ood':evaluate(m,task,16,200000+seed)})
        if step==a.steps: break
        start=time.perf_counter()
        m.train(); x,t,y=generate(task,a.batch,4+step%5,rng)
        logits,_=m(x,t); loss=F.cross_entropy(logits[:,:2],y)
        opt.zero_grad(); loss.backward(); opt.step()
        seconds+=time.perf_counter()-start
    row={'task':task,'kind':kind,'seed':seed,'width':w,'parameters':parameters(m),'train_seconds':seconds,'curve':curve}
    if kind in ('fixed','random','learned'): row['ood_dropout25']=evaluate(m,task,16,200000+seed,.25)
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=300); p.add_argument('--batch',type=int,default=32)
    p.add_argument('--width',type=int,default=24); p.add_argument('--modules',type=int,default=4); p.add_argument('--hops',type=int,default=2)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]); p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS)); p.add_argument('--kinds',nargs='+',choices=KINDS,default=list(KINDS))
    p.add_argument('--output',default='runs/learnability.json'); p.add_argument('--skip-overfit',action='store_true'); a=p.parse_args()
    if min(a.steps,a.batch,a.width,a.modules,a.hops)<1: p.error('positive sizes required')
    torch.set_num_threads(1)
    payload={'status':'exploratory_not_confirmatory','torch':torch.__version__,'config':vars(a),'labels_checked':check_labels(),'overfit':[] if a.skip_overfit else [overfit(k) for k in ('mlp','tied','learned')],'results':[]}
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    for task in a.tasks:
        for kind in a.kinds:
            for seed in a.seeds:
                row=run(task,kind,seed,a); payload['results'].append(row)
                print(task,kind,seed,round(row['curve'][-1]['ood']['accuracy'],4),flush=True)
                out.write_text(json.dumps(payload,indent=2))
    print('saved',out,flush=True)

if __name__=='__main__': main()
