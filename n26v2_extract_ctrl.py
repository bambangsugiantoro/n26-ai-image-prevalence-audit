import glob,io,os,numpy as np,torch,rawpy
from PIL import Image
PFX=os.environ['PFX'];KIND=os.environ['KIND'];OUT=os.path.expanduser('~/deepfake_prev_n26_v2/ctrl_raise/');D=os.path.expanduser('~/deepfake_prev/')
if KIND=='clip':
    import open_clip
    m,_,pre=open_clip.create_model_and_transforms(os.environ['MODEL'])
else:
    import timm
    m=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,num_classes=0,img_size=224)
    pre=timm.data.create_transform(**timm.data.resolve_data_config({"input_size":(3,224,224)},model=m))
    m.encode_image=m.forward
m=m.cuda().half().eval()
CH=[(0,1.0),(90,1.0),(70,0.75),(50,0.5),(30,0.5)]
def cor(i,Q,S):
    if Q==0: return i
    w,h=i.size;i=i.resize((max(64,int(w*S)),max(64,int(h*S))));b=io.BytesIO();i.save(b,'JPEG',quality=Q);b.seek(0);return Image.open(b).convert('RGB')
def jpg(i,q):
    b=io.BytesIO();i.save(b,'JPEG',quality=q);b.seek(0);return Image.open(b).convert('RGB')
def rs(i,lg,kern):
    w,h=i.size;k=lg/max(w,h);return i.resize((round(w*k),round(h*k)),kern)
VAR={'native':lambda i:i,'r1024_lanczos':lambda i:rs(i,1024,Image.LANCZOS),'r640_lanczos':lambda i:rs(i,640,Image.LANCZOS),'r640_bicubic':lambda i:rs(i,640,Image.BICUBIC),'r640_area':lambda i:rs(i,640,Image.BOX),'j95_native':lambda i:jpg(i,95),'j75_native':lambda i:jpg(i,75),'r640_lanczos_j95':lambda i:jpg(rs(i,640,Image.LANCZOS),95)}
fs=sorted(f for f in glob.glob(D+'data/raise/**/*',recursive=True) if f.lower().endswith('.nef'))
class DS(torch.utils.data.Dataset):
    def __len__(s): return len(fs)
    def __getitem__(s,i):
        with rawpy.imread(fs[i]) as r: a=r.postprocess(use_camera_wb=True,output_bps=8)
        im=Image.fromarray(a).convert('RGB');out=[]
        for v,f in VAR.items():
            b=f(im)
            for Q,S in CH: out.append(pre(cor(b,Q,S)))
        return torch.stack(out)
nv=len(VAR);nc=len(CH)
dl=torch.utils.data.DataLoader(DS(),batch_size=2,num_workers=int(os.environ.get('NW','24')))
feats=[]
with torch.no_grad():
    for x in dl:
        b=x.shape[0];x=x.reshape(b*nv*nc,*x.shape[2:])
        feats.append(m.encode_image(x.cuda().half()).float().cpu().numpy().reshape(b,nv,nc,-1))
A=np.concatenate(feats);vn=list(VAR)
for vi,v in enumerate(vn):
    for L in range(nc): np.savez(OUT+PFX+'featL%d_%s.npz'%(L,v),X=A[:,vi,L])
for L,ref,v in ((0,'raise640','r640_lanczos_j95'),(0,'raise','native'),(2,'raise640','r640_lanczos_j95')):
    e=np.load(D+PFX+'featL%d_%s.npz'%(L,ref))['X'];n=A[:,vn.index(v),L]
    print('CHECK',PFX,ref,'vs',v,'L',L,'maxabs',float(np.abs(e-n).max()),'meanabs',float(np.abs(e-n).mean()),flush=True)
print('F_DONE',PFX,len(fs),A.shape,flush=True)
