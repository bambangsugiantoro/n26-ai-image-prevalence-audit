import glob,io,sys,os,numpy as np,torch,pyarrow.parquet as pq
from PIL import Image
PFX=os.environ['PFX'];KIND=os.environ['KIND'];MODEL=os.environ['MODEL']
import timm
if KIND=='clip':
    import open_clip
    m,_,pre=open_clip.create_model_and_transforms(MODEL)
    m=m.cuda().half().eval();enc=m.encode_image
else:
    m=timm.create_model(MODEL,pretrained=True,num_classes=0)
    pre=timm.data.create_transform(**timm.data.resolve_data_config({},model=m))
    m=m.cuda().half().eval();enc=m.forward
CH=[(0,1.0),(90,1.0),(70,0.75),(50,0.5),(30,0.5)]
def cor(i,Q,S):
    if Q==0: return i
    w,h=i.size;i=i.resize((max(64,int(w*S)),max(64,int(h*S))));b=io.BytesIO();i.save(b,'JPEG',quality=Q);b.seek(0);return Image.open(b).convert('RGB')
class DS(torch.utils.data.Dataset):
    def __init__(s,fs,fake,Q,S): s.fs=fs;s.fake=fake;s.Q=Q;s.S=S
    def __len__(s): return len(s.fs)
    def __getitem__(s,i):
        t=pq.read_table(s.fs[i]).to_pydict();ims=[];meta=[]
        for k,im in enumerate(t['image']):
            try: x=pre(cor(Image.open(io.BytesIO(im['bytes'])).convert('RGB'),s.Q,s.S))
            except Exception: continue
            ims.append(x)
            if s.fake: meta.append((1,t['generator'][k],t['file_id'][k]))
            else: meta.append((0,'real_coco',str(t['image_id'][k])))
        return torch.stack(ims),meta,s.fs[i]
class DF(torch.utils.data.Dataset):
    def __init__(s,fs,Q,S): s.fs=fs;s.Q=Q;s.S=S
    def __len__(s): return len(s.fs)
    def __getitem__(s,i): return pre(cor(Image.open(s.fs[i]).convert('RGB'),s.Q,s.S))
f30=sorted(glob.glob('data/f30k/**/*.jpg',recursive=True))
for L,(Q,S) in enumerate(CH):
    for name,pat,fake in [('fake','data/fake_part/data/*.parquet',1),('real','data/real_coco/data/*.parquet',0)]:
        out='%sfeatL%d_%s.npz'%(PFX,L,name)
        if os.path.exists(out): continue
        fs=sorted(glob.glob(pat));dl=torch.utils.data.DataLoader(DS(fs,fake,Q,S),batch_size=None,num_workers=24,prefetch_factor=2)
        F=[];M=[]
        for j,(x,meta,fn) in enumerate(dl):
            with torch.no_grad():
                for a in range(0,len(x),256): F.append(enc(x[a:a+256].cuda().half()).float().cpu().numpy())
            M+=[(fn.split('/')[-1],)+tuple(z) for z in meta]
            if j%50==0: print(PFX,L,name,j,len(M),flush=True)
        np.savez(out,X=np.concatenate(F),y=np.array([z[1] for z in M]),gen=np.array([z[2] for z in M]),fid=np.array([z[3] for z in M]),shard=np.array([z[0] for z in M]))
    out='%sfeatL%d_f30k.npz'%(PFX,L)
    if not os.path.exists(out):
        dl=torch.utils.data.DataLoader(DF(f30,Q,S),batch_size=256,num_workers=24);F=[]
        with torch.no_grad():
            for x in dl: F.append(enc(x.cuda().half()).float().cpu().numpy())
        np.savez(out,X=np.concatenate(F))
    print('LEVEL_DONE',PFX,L,flush=True)
print('EXTRACT_DONE',PFX)
