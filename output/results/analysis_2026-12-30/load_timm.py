import glob,os,timm
from safetensors.torch import load_file
def load(name):
    f=glob.glob(os.path.expanduser(f'~/.cache/huggingface/hub/models--timm--{name}/snapshots/*/model.safetensors'))[0]
    sd=load_file(f); m=timm.create_model(name,pretrained=False,num_classes=0); r=m.load_state_dict(sd,strict=False)
    assert not r.missing_keys and all('head' in k for k in r.unexpected_keys),r
    return m
