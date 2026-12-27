import os,numpy as np,pandas as pd
from v3_core import *
P=os.environ['PFX'];NREP=int(os.environ.get('NREP','20'));BE=200;BA=1000
f0=X(P,0,'fake');gen=f0['gen'];F0=f0['X'];R0=X(P,0,'real')['X']
rng=np.random.default_rng(0)
pr=rng.permutation(len(R0));ptr,pref,pte=pr[:20000],pr[20000:30000],pr[30000:50000]
Gs=sorted(set(gen.tolist()));NT=5000;rows=[]
CH={L:(X(P,L,'real')['X'],X(P,L,'fake')['X']) for L in (0,3)}
def emp(ref,cal,st,a,B,r):
    n=len(ref);tb=np.array([np.quantile(r.choice(ref,n),1-a) for _ in range(B)])
    qb=np.array([(r.choice(st,len(st))>t).mean() for t in tb])
    TG=np.array([[ (r.choice(z,len(z))>t).mean() for t in tb] for z in cal])
    f=lambda tp:np.clip((qb-a)/np.maximum(1e-6,tp-a),0,1)
    return np.quantile(f(TG.max(0)),.05),np.quantile(f(TG.min(0)),.95)
for fam,hg in FAM.items():
    tg=[g for g in Gs if g not in hg]
    idx_tr=np.where(np.isin(gen,tg))[0];idx_te=np.where(np.isin(gen,hg))[0]
    p=rng.permutation(len(idx_tr));k=int(.6*len(idx_tr));Ftr=idx_tr[p[:k]][:60000];Fcal=idx_tr[p[k:]]
    S=fit(R0[ptr],F0[Ftr],1.0)
    for L in (0,3):
        Rc,Fc=CH[L];sref=S(Rc[pref]);sreal=S(Rc[pte]);sfam=S(Fc[idx_te])
        scal=[S(Fc[Fcal[gen[Fcal]==g]]) for g in tg]
        for a in (0.01,0.05):
            for pi in (0.01,0.1):
                ca=[];ce=[];wa=[];we=[]
                for rep in range(NREP):
                    r=np.random.default_rng(7000+rep);nf=int(round(pi*NT))
                    st=np.r_[r.choice(sreal,NT-nf,replace=False),r.choice(sfam,nf,replace=False)]
                    lo,hi,_,_=interval(np.sort(sref),np.sort(st),a,BA,r,[np.sort(z) for z in scal]);ca.append(lo<=pi<=hi);wa.append(hi-lo)
                    lo,hi=emp(sref,scal,st,a,BE,r);ce.append(lo<=pi<=hi);we.append(hi-lo)
                rows.append(dict(pfx=P,fam=fam,level=L,alpha=a,pi=pi,cov_an=np.mean(ca),cov_emp=np.mean(ce),w_an=np.mean(wa),w_emp=np.mean(we)))
        print(P,fam,L,flush=True)
D=pd.DataFrame(rows);D.to_csv('v3_valid_%s.csv'%P,index=False)
print(D[['cov_an','cov_emp','w_an','w_emp']].mean().round(3).to_string());print('VALID_DONE',P)
