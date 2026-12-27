import glob,io,sys,os,numpy as np,torch
from PIL import Image
PFX=os.environ['PFX'];KIND=os.environ['KIND']
if KIND=='clip':
    import open_clip
    m,_,pre=open_clip.create_model_and_transforms(os.environ['MODEL'])
else:
    import timm
    m=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,num_classes=0,img_size=224)
    pre=timm.data.create_transform(**timm.data.resolve_data_config({"input_size":(3,224,224)},model=m))
    m.encode_image=m.forward
m=m.cuda().half().eval()
Q=int(sys.argv[1]);S=float(sys.argv[2]);TAG=sys.argv[3]
B='./'
def cor(i):
    if Q==0: return i
    w,h=i.size;i=i.resize((max(64,int(w*S)),max(64,int(h*S))));b=io.BytesIO();i.save(b,'JPEG',quality=Q);b.seek(0);return Image.open(b).convert('RGB')
SRC=os.environ['SRC'];DIR=os.environ.get('DIR',SRC)
fs=sorted(f for f in glob.glob(B+'data/'+DIR+'/**/*',recursive=True) if f.lower().endswith(('.jpg','.jpeg','.png','.tif','.tiff','.nef')))
def load(p):
    if p.lower().endswith('.nef'):
        import rawpy
        with rawpy.imread(p) as r: a=r.postprocess(use_camera_wb=True,output_bps=8)
        im=Image.fromarray(a).convert('RGB')
        if os.environ.get('PRE')=='640':
            w,h=im.size;k=640/max(w,h);im=im.resize((round(w*k),round(h*k)),Image.LANCZOS);b=io.BytesIO();im.save(b,'JPEG',quality=95);b.seek(0);im=Image.open(b).convert('RGB')
        return im
    return Image.open(p).convert('RGB')
class DS(torch.utils.data.Dataset):
    def __len__(s): return len(fs)
    def __getitem__(s,i): return pre(cor(load(fs[i])))
dl=torch.utils.data.DataLoader(DS(),batch_size=256,num_workers=24)
F=[]
with torch.no_grad():
    for x in dl: F.append(m.encode_image(x.cuda().half()).float().cpu().numpy())
np.savez(B+PFX+'featL'+TAG+'_'+SRC+'.npz',X=np.concatenate(F))
print('F_DONE',TAG,len(fs),flush=True)
