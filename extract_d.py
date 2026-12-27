import glob,io,sys,numpy as np,torch,pyarrow.parquet as pq
from PIL import Image
import open_clip,os
PFX=os.environ['PFX']
import timm; m=timm.create_model("vit_base_patch14_dinov2.lvd142m",pretrained=True,num_classes=0,img_size=224); pre=timm.data.create_transform(**timm.data.resolve_data_config({"input_size":(3,224,224)},model=m))
m=m.cuda().half().eval(); m.encode_image=m.forward
B='./'
def cor(i):
    if int(sys.argv[1])==0: return i
    w,h=i.size;i=i.resize((max(64,int(w*float(sys.argv[2]))),max(64,int(h*float(sys.argv[2])))));b=io.BytesIO();i.save(b,'JPEG',quality=int(sys.argv[1]));b.seek(0);return Image.open(b).convert('RGB')
class DS(torch.utils.data.Dataset):
    def __init__(s,fs,fake): s.fs=fs; s.fake=fake
    def __len__(s): return len(s.fs)
    def __getitem__(s,i):
        t=pq.read_table(s.fs[i]).to_pydict(); ims=[]; meta=[]
        for k,im in enumerate(t['image']):
            try: x=pre(cor(Image.open(io.BytesIO(im['bytes'])).convert('RGB')))
            except Exception: continue
            ims.append(x)
            if s.fake: meta.append((1,t['generator'][k],t['file_id'][k]))
            else: meta.append((0,'real_coco',str(t['image_id'][k])))
        return torch.stack(ims),meta,s.fs[i]
out={}
for name,pat,fake in [('fake',B+'data/fake_part/data/*.parquet',1),('real',B+'data/real_coco/data/*.parquet',0)]:
    fs=sorted(glob.glob(pat)); print(name,len(fs),flush=True)
    dl=torch.utils.data.DataLoader(DS(fs,fake),batch_size=None,num_workers=24,prefetch_factor=2)
    F=[];M=[]
    for j,(x,meta,fn) in enumerate(dl):
        with torch.no_grad():
            for a in range(0,len(x),256):
                F.append(m.encode_image(x[a:a+256].cuda().half()).float().cpu().numpy())
        M+= [(fn.split('/')[-1],)+tuple(z) for z in meta]
        print(name,j,len(M),flush=True)
    np.savez(B+f'{PFX}featL{sys.argv[3]}_{name}.npz',X=np.concatenate(F),y=np.array([z[1] for z in M]),gen=np.array([z[2] for z in M]),fid=np.array([z[3] for z in M]),shard=np.array([z[0] for z in M]))
print('EXTRACT_DONE')
