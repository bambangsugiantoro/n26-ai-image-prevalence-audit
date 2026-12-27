import os,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
P=os.environ['PFX']
FAM={'GAN':['BigGAN','CycleGAN','GANformer','GauGAN','ProGAN','ProjectedGAN','StarGAN','StyleGAN1','StyleGAN2','StyleGAN3','CIPS','SN-PatchGAN','Diffusion GAN (ProjectedGAN)','Diffusion GAN (StyleGAN2)','Denoising Diffusion GAN'],
'PixelDiff':['ADM','DDPM','Glide','DeepFloyd IF','Palette','DALL-E 3','Midjourney'],
'LatentDiff':['Latent Diffusion','Stable Diffusion 1.4','Stable Diffusion 1.5','Stable Diffusion 2.1','Stable Diffusion XL 1.0','FLUX 1 Dev','FLUX 1 Schnell','VQ-Diffusion'],
'Other':['VQGAN','IMLE','Cascaded Refinement Networks','LaMa','MAT','FaceSynthetics']}
def X(L,k): return np.load(P+'featL%d_%s.npz'%(L,k))
f0=np.load(P+'featL0_fake.npz');gen=f0['gen'];F0=f0['X'];R0=np.load(P+'featL0_real.npz')['X']
rng=np.random.default_rng(0)
pr=rng.permutation(len(R0));ptr,pref,pte=pr[:20000],pr[20000:30000],pr[30000:50000]
Gs=sorted(set(gen.tolist()));assert sum(len(v) for v in FAM.values())==len(Gs)==36,len(Gs)
rows=[]
for fam,hg in FAM.items():
    tg=[g for g in Gs if g not in hg]
    idx_tr=np.where(np.isin(gen,tg))[0]
    p=rng.permutation(len(idx_tr));k=int(.6*len(idx_tr));Ftr=idx_tr[p[:k]][:60000];Fcal=idx_tr[p[k:]]
    sc=StandardScaler().fit(np.r_[R0[ptr],F0[Ftr]])
    clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.r_[R0[ptr],F0[Ftr]]),np.r_[np.zeros(len(ptr)),np.ones(len(Ftr))])
    S=lambda A:clf.decision_function(sc.transform(A))
    for L in (0,3):
        Rc=X(L,'real')['X'];Fc=X(L,'fake')['X']
        sref=S(Rc[pref])
        scal={g:S(Fc[Fcal[gen[Fcal]==g]]) for g in tg}
        sho={g:S(Fc[np.where(gen==g)[0]]) for g in hg}
        for a in (0.01,0.05):
            t=np.quantile(sref,1-a)
            tr=np.array([(v>t).mean() for v in scal.values()]);ho=np.array([(v>t).mean() for v in sho.values()])
            lo,hi=tr.min(),tr.max()
            out=int(((ho<lo)|(ho>hi)).sum());below=int((ho<lo).sum())
            rows.append(dict(pfx=P,family=fam,level=L,alpha=a,tr_min=round(lo,3),tr_max=round(hi,3),ho_min=round(ho.min(),3),ho_mean=round(ho.mean(),3),ho_max=round(ho.max(),3),n_ho=len(ho),n_out=out,n_below=below,warn=int(out>0)))
D=pd.DataFrame(rows);D.to_csv(P+'diag.csv',index=False);print(D.to_string(index=False))
