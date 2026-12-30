"""Validation images: features of SigLIP 2 (image and caption) and DINOv2, frozen."""
import sys,time,numpy as np,torch
from transformers import AutoModel,AutoTokenizer,AutoImageProcessor
from vlm_cbir import data
S=sys.argv[1]; T=time.time(); out={}
MODELS={'siglip2':('google/siglip2-base-patch16-224','75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2'),'dinov2':('facebook/dinov2-base','f9e44c814b77203eaa57a6bdbbd535f21ede1415')}
for n,(repo,rev) in MODELS.items():
    m=AutoModel.from_pretrained(repo,revision=rev,dtype=torch.float16).eval().cuda(); c=AutoImageProcessor.from_pretrained(repo,revision=rev)
    mu,sd=(torch.tensor(x).view(1,3,1,1).cuda().half() for x in(c.image_mean,c.image_std)); print(n,type(m).__name__,'mean',c.image_mean,'std',c.image_std,flush=True)
    tok=AutoTokenizer.from_pretrained(repo,revision=rev) if n=='siglip2' else None
    pick=lambda o:o if torch.is_tensor(o) else o.pooler_output
    for d in('Corel-10K','GHIM-10K'):
        it=data.load_items(d); v=data.load_split(d,it)['val']; im=data.load_images(d,it.paths); f=[]; t=[]
        with torch.inference_mode():
            for i in range(0,len(v),16):
                x=(torch.from_numpy(np.stack([im[j] for j in v[i:i+16]])).cuda().half()/255-mu)/sd
                f.append(pick(m.get_image_features(pixel_values=x)) if tok else m(pixel_values=x).pooler_output); f[-1]=f[-1].float().cpu()
            if tok:
                cap=[it.captions[j].lower() for j in v]; L=[len(tok(c).input_ids) for c in cap]; print(d,'caption tokens mean',np.mean(L),'cut at 64:',np.mean(np.array(L)>64),flush=True)
                for i in range(0,len(v),32):
                    k=tok(cap[i:i+32],padding='max_length',max_length=64,truncation=True,return_tensors='pt').input_ids.cuda(); t.append(pick(m.get_text_features(input_ids=k)).float().cpu())
        out[f'{d}|{n}']=torch.cat(f).numpy(); assert np.isfinite(out[f'{d}|{n}']).all()
        if t:
            out[f'{d}|{n}_text']=b=torch.cat(t).numpy(); a=out[f'{d}|{n}']; N=lambda x:x/np.linalg.norm(x,axis=1,keepdims=True); s=N(a)@N(b).T
            print(d,'own caption ranked first for',round(100*np.mean(s.argmax(1)==np.arange(len(v))),1),'% of photos (chance 0.1)',flush=True)
        print(d,n,out[f'{d}|{n}'].shape,round(time.time()-T),'s',flush=True)
    del m; torch.cuda.empty_cache()
np.savez(S+'/encoders.npz',**out)
