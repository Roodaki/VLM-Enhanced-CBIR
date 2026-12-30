import sys,numpy as np
sys.path.insert(0,'.')
from vlm_cbir import data
from vlm_cbir.report import bootstrap
N=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True); Z=np.load(sys.argv[1]+'/second.npz'); W=np.round(np.arange(0,1.01,.1),1)
for D in('Corel-10K','GHIM-10K'):
    it=data.load_items(D); v=data.load_split(D,it)['val']; y=it.labels[v]; E=lambda n,k:N(np.load(f'output/embeddings/{D}/{n}_seed0.npz')[k][v].astype(np.float32)); G=lambda x:x@x.T
    def ap(S):
        S=S.copy(); np.fill_diagonal(S,-np.inf); h=(y[np.argsort(-S,1)[:,:-1]]==y[:,None]).astype(float); return (h*np.cumsum(h,1)/np.arange(1,h.shape[1]+1)).sum(1)/h.sum(1)
    cx,vt=(G(N(Z[f'{D}|{k}'])) for k in('convnext_base','vit_base_patch16_224'))
    def mix(a,*b):  # best weights on these images; grid step .1 for one, .1 for two
        r=[(ap(a*(1-w)+b[0]*w),(w,)) for w in W] if len(b)==1 else [(ap(a*(1-w-u)+b[0]*w+b[1]*u),(w,u)) for w in W[:8] for u in W[:8] if w+u<=.9]
        return max(r,key=lambda t:t[0].mean())
    def show(n,r,ref=None):
        t=''
        if ref is not None: lo,hi=bootstrap(r[0]-ref,y,1500); t=f'{100*(r[0]-ref).mean():+.1f} [{100*lo:+.1f},{100*hi:+.1f}]'
        print(f'{D[:5]} {n:52} {100*r[0].mean():.1f} {r[1]} {t}',flush=True)
    I,Tx=G(E('zeroshot','img')),G(E('zeroshot','txt')); show('ConvNeXt alone',(ap(cx),'')); show('ViT-IN21k alone',(ap(vt),''))
    c=mix(I,Tx); a=mix(I,cx); b=mix(I,vt); show('untrained CLIP',(ap(I),'')); show('CLIP + captions',c); show('CLIP + ConvNeXt | captions minus this ->',a); show('   captions minus ConvNeXt',c,a[0]); show('CLIP + ViT',b); show('   captions minus ViT',c,b[0]); show('CLIP + ConvNeXt + captions, over CLIP + ConvNeXt',mix(I,cx,Tx),a[0]); show('ConvNeXt + captions, over ConvNeXt',mix(cx,Tx),ap(cx))
    if D[0]=='C':
        I,Tx=G(E('classid','img')),G(E('twostage','txt')); c=mix(I,Tx); a=mix(I,cx); b=mix(I,vt)
        show('label-trained image encoder',(ap(I),'')); show('  + captions (two-stage)',c,ap(I)); show('  + ConvNeXt',a,ap(I)); show('  + ViT',b,ap(I)); show('  captions minus ConvNeXt',c,a[0]); show('  + ConvNeXt + captions, over + ConvNeXt',mix(I,cx,Tx),a[0])
