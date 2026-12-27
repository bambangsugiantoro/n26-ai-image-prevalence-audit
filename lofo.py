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
rows=[];B=150;NREP=20;NT=5000;NREF=10000
for fam,hg in FAM.items():
    tg=[g for g in Gs if g not in hg]
    idx_tr=np.where(np.isin(gen,tg))[0];idx_te=np.where(np.isin(gen,hg))[0]
    p=rng.permutation(len(idx_tr));k=int(.6*len(idx_tr));Ftr=idx_tr[p[:k]][:60000];Fcal=idx_tr[p[k:]]
    sc=StandardScaler().fit(np.r_[R0[ptr],F0[Ftr]])
    clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.r_[R0[ptr],F0[Ftr]]),np.r_[np.zeros(len(ptr)),np.ones(len(Ftr))])
    S=lambda A:clf.decision_function(sc.transform(A))
    for L in (0,3):
        Rc=X(L,'real')['X'];Fc=X(L,'fake')['X']
        sref_all=S(Rc[pref]);sreal_te=S(Rc[pte]);sfam=S(Fc[idx_te])
        scal={g:S(Fc[Fcal[gen[Fcal]==g]]) for g in tg}
        for a in (0.01,0.05):
            for pi in (0.001,0.01,0.1):
                cov_b=[];cov_n=[];wid=[];err=[]
                for rep in range(NREP):
                    r=np.random.default_rng(1000*rep+int(pi*1000)+L)
                    sref=r.choice(sref_all,NREF,replace=False)
                    nf=int(round(pi*NT));st=np.r_[r.choice(sreal_te,NT-nf,replace=False),r.choice(sfam,nf,replace=False)]
                    t=np.quantile(sref,1-a)
                    tprs=np.array([(v>t).mean() for v in scal.values()]);tm,tlo,thi=tprs.mean(),tprs.min(),tprs.max()
                    q=(st>t).mean();est=np.clip((q-a)/(tm-a),0,1)
                    lo=[];hi=[];nlo=[];nhi=[]
                    for b in range(B):
                        rb=r.choice(sref,NREF);tb=np.quantile(rb,1-a);qb=(r.choice(st,NT)>tb).mean()
                        f=lambda tp:np.clip((qb-a)/(tp-a),0,1)
                        lo.append(f(thi));hi.append(f(tlo));nlo.append(f(tm))
                    L_,U_=np.quantile(lo,.05),np.quantile(hi,.95);nL,nU=np.quantile(nlo,.05),np.quantile(nlo,.95)
                    cov_b.append(L_<=pi<=U_);cov_n.append(nL<=pi<=nU);wid.append(U_-L_);err.append(est-pi)
                rows.append(dict(pfx=P,family=fam,level=L,alpha=a,pi=pi,cov_bounds=np.mean(cov_b),cov_nobounds=np.mean(cov_n),width=np.mean(wid),bias=np.mean(err),mae=np.mean(np.abs(err))))
        print(fam,L,'done',flush=True)
D=pd.DataFrame(rows);D.to_csv(P+'lofo.csv',index=False)
print(D.groupby(['family','level'])[['cov_bounds','cov_nobounds','width']].mean().round(3).to_string())
print(D.groupby(['pi'])[['cov_bounds','cov_nobounds','width']].mean().round(3).to_string())
