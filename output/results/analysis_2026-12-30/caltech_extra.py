"""Extra, exploratory checks of two-stage SigLIP 2 on Caltech-256, validation images: run from the project root with PYTHONPATH=."""
import sys, io, contextlib, numpy as np
sys.argv=["s","Caltech-256"]; sys.path.insert(0,"output/results/analysis_2026-12-30")
with contextlib.redirect_stdout(io.StringIO()):
    from shared_space import *
p,t,u=load("classid_siglip2","img"),load("twostage_siglip2","txt"),load("classid_siglip2","txt")
z,zt=load("zeroshot_siglip2","img"),load("zeroshot_siglip2","txt")
P=ap(sim(p)); b=fit({(1-w,w):sim((1-w)*p+w*t) for w in W}); l=fit({(1-w,w):sim((1-w)*p+w*u) for w in W}); lu=fit({(1-w,w):(1-w)*sim(p)+w*sim(zt) for w in W})
bs=fit({(1-w,w):(1-w)*sim(p)+w*sim(t) for w in W})
Z=ap(sim(z)); zb=fit({(1-w,w):sim((1-w)*z+w*zt) for w in W}); zs=fit({(1-w,w):(1-w)*sim(z)+w*sim(zt) for w in W})
show("training, photos only",(P,[1]),(Z,[1])); show("untrained, vectors",zb,(Z,[1])); show("untrained, sims",zs,(Z,[1]))
show("class texts' text side, vectors",l,(P,[1])); show("untrained captions, sims",lu,(P,[1])); show("two-stage sims",bs,(P,[1])); show("two-stage minus class-text side, vectors",b,l)
print("captions only",ap(sim(t)).mean(),ap(sim(zt)).mean())
c=np.unique(y); m=lambda a:np.array([a[y==k].mean() for k in c])
d=m(b[0])-m(P); ds=m(bs[0])-m(P); r=np.random.default_rng(0); q=lambda d:np.percentile([d[r.integers(0,len(d),len(d))].mean() for _ in range(5000)],[2.5,97.5])*100
print("each group counts the same: photos",m(P).mean(),"vectors",m(b[0]).mean(),d.mean()*100,q(d),"sims",ds.mean()*100,q(ds)); print("groups better/worse",(d>1e-9).sum(),(d<-1e-9).sum(),(abs(d)<=1e-9).sum())
g=np.array([open and items.classes[k] if hasattr(items,'classes') else k for k in c]); o=np.argsort(d); print("worst",[(g[i],round(100*d[i],1)) for i in o[:6]]); print("best",[(g[i],round(100*d[i],1)) for i in o[-8:]])
