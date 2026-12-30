import sys;sys.path.append(sys.argv[1])
from load_timm import load
import sys,json,glob,time,numpy as np,torch,timm
sys.path[:0]=['.','kaggle']
from score_prompts import to_text,fused_score,average_precision,interval,WEIGHTS
from vlm_cbir import data
from vlm_cbir.model import build_model,embed_images,embed_texts,tokenize
T=time.time(); ix=json.load(open('output/kaggle/pilot_prompts_index.json')); ids={d:[i for i,(x,_) in ix.items() if x==d] for d in('Corel-10K','GHIM-10K')}
P={}
for f in glob.glob('output/kaggle/replies_cbir-caption-pilot*/*.jsonl'):
    for l in open(f,encoding='utf-8'): r=json.loads(l); i,p=r['id'].split('|'); P.setdefault(p,{})[i]=to_text(r['raw'],r['complete']) or 'a photo'
P['name + sentences']={i:P['label'][i]+'. '+P['sentences'][i] for i in ix}
m,_=build_model('cuda','projection'); m.eval().half(); cx=load('convnext_base.fb_in22k_ft_in1k').eval().half().cuda()
mu,sd=(torch.tensor(cx.pretrained_cfg[k]).view(1,3,1,1).cuda().half() for k in('mean','std')); V={};X={};Y={};first={}
N=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True)
with torch.inference_mode(), torch.amp.autocast('cuda'):
    for d in ids:
        it=data.load_items(d); at={p:k for k,p in enumerate(it.paths)}; k=[at[ix[i][1]] for i in ids[d]]; im=data.load_images(d,it.paths); Y[d]=it.labels[k]; first|={i:it.captions[j] for i,j in zip(ids[d],k)}
        a,b=[],[]
        for s in range(0,len(k),16):
            z=np.stack([im[j] for j in k[s:s+16]]); a.append(embed_images(m,z,'cuda').float().cpu()); b.append(cx((torch.from_numpy(z).cuda().half()/255-mu)/sd).float().cpu())
        V[d],X[d]=torch.cat(a).numpy(),N(torch.cat(b).numpy())
    P['first (Llama 4)']=first; E={}
    for p,t in P.items():
        E[p]={}
        for d in ids:
            a,b=tokenize([t[i] for i in ids[d]]); E[p][d]=torch.cat([embed_texts(m,a[s:s+64],b[s:s+64],'cuda').float().cpu() for s in range(0,len(a),64)]).numpy()
print('features',round(time.time()-T),flush=True)
def late(x,t,y): return sum(average_precision(np.hstack([np.sqrt(1-w)*x,np.sqrt(w)*t]),y) for w in WEIGHTS)/len(WEIGHTS)
A={p:{d:fused_score(V[d],E[p][d],Y[d]) for d in ids} for p in P}; B={p:{d:late(X[d],E[p][d],Y[d]) for d in ids} for p in P}
print('image only CLIP',[round(100*average_precision(V[d],Y[d]).mean(),1) for d in ids],'ConvNeXt',[round(100*average_precision(X[d],Y[d]).mean(),1) for d in ids])
print('ConvNeXt + CLIP image, no text',[round(100*late(X[d],V[d],Y[d]).mean(),1) for d in ids])
rng=np.random.default_rng(0)
for nm,Q in(('CLIP images',A),('ConvNeXt images',B)):
    print('==',nm); main=['v5','tags','sentences','plain','retrieval']
    C={p:[np.array([Q[p][d][Y[d]==c].mean() for c in np.unique(Y[d])]) for d in ids] for p in Q}; win=dict.fromkeys(main,0)
    for _ in range(4000):
        r=[rng.integers(len(c),size=len(c)) for c in C['v5']]; win[max(main,key=lambda p:sum(c[k].mean() for c,k in zip(C[p],r)))]+=1
    for p in sorted(Q,key=lambda p:-np.mean([Q[p][d].mean() for d in ids])):
        df=[Q['sentences'][d]-Q[p][d] for d in ids]; lo,hi=interval(df,[Y[d] for d in ids])
        print(f"{p:26} {100*np.mean([Q[p][d].mean() for d in ids]):.2f}",[round(100*Q[p][d].mean(),1) for d in ids],f'| sentences leads by {100*np.mean([x.mean() for x in df]):+.2f} [{100*lo:+.2f},{100*hi:+.2f}]',f'| best in {win[p]/40:.0f}% of resamples' if p in win else '')
