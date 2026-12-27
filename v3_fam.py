import os,numpy as np,pandas as pd
from v3_core import *
P=os.environ['PFX'];CC=float(os.environ.get('CC','1.0'));NREP=int(os.environ.get('NREP','100'));B=int(os.environ.get('B','1000'))
f0=X(P,0,'fake');gen=f0['gen'];F0=f0['X'];R0=X(P,0,'real')['X']
rng=np.random.default_rng(0)
pr=rng.permutation(len(R0));ptr,pref,pte=pr[:20000],pr[20000:30000],pr[30000:50000]
Gs=sorted(set(gen.tolist()));assert sum(len(v) for v in FAM.values())==len(Gs)==36,len(Gs)
NT=5000;rows=[]
CH={L:(X(P,L,'real')['X'],X(P,L,'fake')['X']) for L in range(5)}
for fam,hg in FAM.items():
    tg=[g for g in Gs if g not in hg]
    idx_tr=np.where(np.isin(gen,tg))[0];idx_te=np.where(np.isin(gen,hg))[0]
    p=rng.permutation(len(idx_tr));k=int(.6*len(idx_tr));Ftr=idx_tr[p[:k]][:60000];Fcal=idx_tr[p[k:]]
    S=fit(R0[ptr],F0[Ftr],CC)
    for L in range(5):
        Rc,Fc=CH[L]
        sref=np.sort(S(Rc[pref]));sreal_te=S(Rc[pte]);sfam=S(Fc[idx_te])
        scal=[np.sort(S(Fc[Fcal[gen[Fcal]==g]])) for g in tg]
        for a in (0.01,0.05):
            t=np.quantile(sref,1-a);tprs=np.array([exc(v,t) for v in scal]);tm,tlo,thi=tprs.mean(),tprs.min(),tprs.max()
            for pi in (0.001,0.01,0.1):
                cb=[];cn=[];wd=[];er=[]
                for rep in range(NREP):
                    r=np.random.default_rng(1000*rep+int(pi*1000)+L)
                    nf=int(round(pi*NT));st=np.r_[r.choice(sreal_te,NT-nf,replace=False),r.choice(sfam,nf,replace=False)]
                    q=(st>t).mean();est=np.clip((q-a)/(tm-a),0,1)
                    lo,hi,nl,nh=interval(sref,np.sort(st),a,B,r,scal)
                    cb.append(lo<=pi<=hi);cn.append(nl<=pi<=nh);wd.append(hi-lo);er.append(est-pi)
                rows.append(dict(cc=CC,pfx=P,family=fam,level=L,alpha=a,pi=pi,trmin=round(tprs.min(),4),cov_bounds=np.mean(cb),cov_nobounds=np.mean(cn),width=np.mean(wd),bias=np.mean(er),mae=np.mean(np.abs(er)),nrep=NREP,B=B))
    print(P,fam,'done',flush=True)
D=pd.DataFrame(rows);D.to_csv('v3_fam_%sC%s.csv'%(P,CC),index=False)
print(D.groupby(['level'])[['cov_bounds','cov_nobounds']].mean().round(3).to_string());print('FAM_DONE',P,CC)
