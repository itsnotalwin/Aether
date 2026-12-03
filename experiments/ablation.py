"""R1.E2: exploratory encoder and routing ablations, CPU only."""
import argparse, json, time, platform
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from aether import Model
from learnability import generate, reference, parameters, make

KINDS = ('encoder', 'encoder_matched', 'tied_matched', 'random', 'learned', 'balanced', 'dropout')
SEEDS = (10, 11, 12, 13, 14)

class Encoder(Model):
    def __init__(self, width, modules, hops):
        super().__init__('mlp', width, modules, hops)
        del self.core
    def forward(self, x, task, drop=0.):
        _, h = self.encoder(self.embed(x), self.task(task).unsqueeze(0))
        return self.out(h[0]), []

def build(kind, seed):
    w, modules, hops = 24, 4, 2
    torch.manual_seed(seed)
    if kind == 'encoder': return Encoder(w, modules, hops)
    if kind == 'encoder_matched':
        target = parameters(Model('learned', w, modules, hops))
        width = min(range(1, 97), key=lambda k: abs(6*k*k+30*k+11-target))
        torch.manual_seed(seed)
        return Encoder(width, modules, hops)
    if kind == 'tied_matched': return make(kind, w, modules, hops)[0]
    return Model('learned' if kind in ('balanced','dropout') else kind, w, modules, hops)

@torch.no_grad()
def evaluate(model, task, length, seed, drop=0., reset_free=False):
    model.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+700000)
        rng = torch.Generator().manual_seed(seed)
        if reset_free:
            x = torch.randint(2, (512,length), generator=rng)
            t = torch.randint(2, (512,), generator=rng)
            y = (t+x.sum(1))%2
        else: x,t,y = generate(task,512,length,rng)
        logits, routes = model(x,t,drop)
        counts = torch.zeros(model.modules,dtype=torch.long)
        for ids in routes: counts += torch.bincount(ids.cpu(),minlength=model.modules)
        probs = counts.float()/max(1,int(counts.sum()))
        entropy = float(-(probs*probs.clamp_min(1e-12).log()).sum()/torch.tensor(float(model.modules)).log())
        return {'accuracy':float((logits[:,:2].argmax(1)==y).float().mean()), 'majority':max(float(y.float().mean()),1-float(y.float().mean())), 'route_counts':counts.tolist(), 'route_entropy':entropy}

def run(task,kind,seed,steps):
    m=build(kind,seed)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    rng=torch.Generator().manual_seed(seed+10000)
    captured=[]
    hook=m.router.register_forward_hook(lambda module,args,out: captured.append(out)) if kind=='balanced' else None
    elapsed=0.; curve=[]
    for step in range(steps):
        start=time.perf_counter(); m.train(); captured.clear()
        x,t,y=generate(task,32,4+step%5,rng)
        logits,_=m(x,t,.25 if kind=='dropout' else 0.)
        loss=F.cross_entropy(logits[:,:2],y)
        if kind=='balanced':
            # Encourage uniform aggregate soft routing without imposing a per-example path.
            p=torch.cat(captured).softmax(-1).mean(0)
            loss=loss+.1*(p*(p.clamp_min(1e-12)*m.modules).log()).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        elapsed+=time.perf_counter()-start
        if step+1 in (100,200,steps):
            curve.append({'step':step+1,'loss':float(loss.detach()),'dev16':evaluate(m,task,16,300000+seed)['accuracy']})
    if hook: hook.remove()
    row={'task':task,'kind':kind,'seed':seed,'parameters':parameters(m),'seconds':elapsed,'curve':curve,'tests':{}}
    for length in (8,16,32,64):
        for drop in ((0.,.25) if kind in ('random','learned','balanced','dropout') else (0.,)):
            row['tests'][f'L{length}_d{drop}']=evaluate(m,task,length,400000+seed+length,drop)
        if task=='state': row['tests'][f'RF{length}']=evaluate(m,task,length,500000+seed+length,reset_free=True)
    return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=['state','parity']);p.add_argument('--steps',type=int,default=400);p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--output',required=True);a=p.parse_args()
    if a.steps<1: p.error('steps must be positive')
    torch.set_num_threads(1)
    payload={'status':'exploratory','torch':torch.__version__,'python':platform.python_version(),'config':vars(a),'results':[]}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    for kind in KINDS:
        for seed in a.seeds:
            row=run(a.task,kind,seed,a.steps);payload['results'].append(row)
            out.write_text(json.dumps(payload,indent=2));print(a.task,kind,seed,row['tests']['L32_d0.0']['accuracy'],flush=True)
if __name__=='__main__':main()
