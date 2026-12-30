"""Compare frozen image encoders, alone, in pairs and with captions, on validation images.

python compare.py FOLDER DATASET. Similarity matrices are standardised, then added. Weights are
cross-fitted: chosen on four fifths of the queries and scored on the remaining fifth.
"""
import sys,itertools,json,numpy as np,torch
from vlm_cbir import data
from vlm_cbir.report import bootstrap
S,D=sys.argv[1:3]; torch.set_num_threads(3)
it=data.load_items(D); v=data.load_split(D,it)['val']; y=it.labels[v]; Y=torch.tensor(y); n=len(v)
A,B=np.load(S+'/second.npz'),np.load(S+'/encoders.npz'); C=np.load(f'output/embeddings/{D}/zeroshot_seed0.npz')
F={'CLIP':C['img'][v],'SigLIP2':B[f'{D}|siglip2'],'DINOv2':B[f'{D}|dinov2'],'ConvNeXt':A[f'{D}|convnext_base']}; X={'CLIP captions':C['txt'][v],'SigLIP2 captions':B[f'{D}|siglip2_text']}
off=~torch.eye(n,dtype=bool)
def sim(x):
    x=torch.tensor(x.astype(np.float32)); x=x/x.norm(dim=1,keepdim=True); s=x@x.T; return (s-s[off].mean())/s[off].std()
F={k:sim(x) for k,x in F.items()}; X={k:sim(x) for k,x in X.items()}; r=torch.arange(1,n)
def ap(s):
    s=s.clone(); s.fill_diagonal_(-1e9); h=(Y[s.argsort(1,descending=True)[:,:-1]]==Y[:,None]).float(); return ((h*h.cumsum(1)/r).sum(1)/h.sum(1)).numpy()
fold=np.random.default_rng(0).permutation(n)%5
def mix(*m):
    W=[(1-w,w) for w in np.arange(0,1.001,.1)] if len(m)==2 else [(1-a-b,a,b) for a in np.arange(0,.801,.1) for b in np.arange(0,.801,.1) if a+b<1.001]
    P=np.stack([ap(sum(w*x for w,x in zip(ws,m))) for ws in W]); o=np.empty(n)
    for f in range(5): o[fold==f]=P[P[:,fold!=f].mean(1).argmax(),fold==f]
    return o,tuple(round(float(w),1) for w in W[P.mean(1).argmax()])
def gain(a,b): d=(a-b).astype(float); lo,hi=bootstrap(d,y,2000); return f'{100*d.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]'
one={k:ap(x) for k,x in F.items()}; txt={k:ap(x) for k,x in X.items()}; out={'alone':{k:float(x.mean()) for k,x in one.items()}}
for k,x in one.items(): print(D,f'{k:9} alone {100*x.mean():.1f}',flush=True)
for k,x in txt.items(): print(D,f'{k} alone {100*x.mean():.1f}',flush=True)
tb=max(txt,key=lambda k:txt[k].mean())
for k in F:
    for t in X: o,w=mix(F[k],X[t]); print(D,f'{k:9} + {t:16} {100*o.mean():.1f} {w} adds {gain(o,one[k])}',flush=True)
pairs={}
for a,b in itertools.combinations(F,2): pairs[a,b]=mix(F[a],F[b]); print(D,f'{a} + {b}: {100*pairs[a,b][0].mean():.1f} {pairs[a,b][1]}',flush=True)
best=max(pairs,key=lambda k:pairs[k][0].mean()); s1=max(one,key=lambda k:one[k].mean())
base,name=(pairs[best][0],' + '.join(best)) if pairs[best][0].mean()>one[s1].mean() else (one[s1],s1)
for t in X: o,w=mix(F[best[0]],F[best[1]],X[t]); print(D,f'BEST IMAGE-ONLY {name} {100*base.mean():.1f}; with {t} {100*o.mean():.1f} {w} adds {gain(o,base)}',flush=True)
rng=np.random.default_rng(1); sh=X[tb][torch.tensor(p:=rng.permutation(n))][:,torch.tensor(p)]; o,w=mix(F[s1],sh); print(D,f'control, captions given to the wrong photos: {s1} + shuffled adds {gain(o,one[s1])} {w}')
