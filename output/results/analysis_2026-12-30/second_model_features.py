"""Validation images only: features of image models already on disk."""
import sys,time;sys.path.append(sys.argv[1])
from load_timm import load
import sys,time,numpy as np,torch,timm
from vlm_cbir import data
S=sys.argv[1]; T=time.time(); out={}
for name in('convnext_base.fb_in22k_ft_in1k','vit_base_patch16_224.augreg2_in21k_ft_in1k'):
    m=load(name).eval().half().cuda(); c=m.pretrained_cfg; mu,sd=(torch.tensor(c[k]).view(1,3,1,1).cuda().half() for k in('mean','std'))
    for d in('Corel-10K','GHIM-10K'):
        it=data.load_items(d); v=data.load_split(d,it)['val']; im=data.load_images(d,it.paths); f=[]
        with torch.inference_mode():
            for i in range(0,len(v),16): f.append(m((torch.from_numpy(np.stack([im[j] for j in v[i:i+16]])).cuda().half()/255-mu)/sd).float().cpu())
        out[f'{d}|{name.split(".")[0]}']=torch.cat(f).numpy(); print(d,name,out[f'{d}|{name.split(".")[0]}'].shape,round(time.time()-T),'s',flush=True); np.savez(S+'/second.npz',**out)
    del m; torch.cuda.empty_cache()
