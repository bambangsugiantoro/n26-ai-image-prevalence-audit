import os,numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
FAM={'GAN':['BigGAN','CycleGAN','GANformer','GauGAN','ProGAN','ProjectedGAN','StarGAN','StyleGAN1','StyleGAN2','StyleGAN3','CIPS','SN-PatchGAN','Diffusion GAN (ProjectedGAN)','Diffusion GAN (StyleGAN2)','Denoising Diffusion GAN'],
'PixelDiff':['ADM','DDPM','Glide','DeepFloyd IF','Palette','DALL-E 3','Midjourney'],
'LatentDiff':['Latent Diffusion','Stable Diffusion 1.4','Stable Diffusion 1.5','Stable Diffusion 2.1','Stable Diffusion XL 1.0','FLUX 1 Dev','FLUX 1 Schnell','VQ-Diffusion'],
'Other':['VQGAN','IMLE','Cascaded Refinement Networks','LaMa','MAT','FaceSynthetics']}
def X(P,L,k): return np.load(P+'featL%d_%s.npz'%(L,k))
def boot_thr(sref_sorted,a,B,rng):
    # exact bootstrap distribution of the (1-a) order statistic of a resample of the reference
    n=len(sref_sorted);k=int(round((n-1)*(1-a)))
    u=rng.beta(k+1,n-k,size=B);return sref_sorted[np.minimum((u*n).astype(np.int64),n-1)]
def exc(sorted_arr,t): return 1-np.searchsorted(sorted_arr,t,side='right')/len(sorted_arr)
def fit(Rtr,Ftr,C=1.0):
    A=np.r_[Rtr,Ftr];sc=StandardScaler().fit(A)
    clf=LogisticRegression(C=C,max_iter=300,class_weight='balanced').fit(sc.transform(A),np.r_[np.zeros(len(Rtr)),np.ones(len(Ftr))])
    return lambda Z:clf.decision_function(sc.transform(Z))
def interval(sref_sorted,st_sorted,a,B,rng,cal_sorted):
    tb=boot_thr(sref_sorted,a,B,rng);n=len(st_sorted)
    qb=rng.binomial(n,np.clip(exc(st_sorted,tb),0,1))/n
    TG=np.array([exc(z,tb) for z in cal_sorted]);tmin,tmax,tmean=TG.min(0),TG.max(0),TG.mean(0)
    f=lambda tp:np.clip((qb-a)/np.maximum(1e-6,tp-a),0,1)
    return np.quantile(f(tmax),.05),np.quantile(f(tmin),.95),np.quantile(f(tmean),.05),np.quantile(f(tmean),.95)
