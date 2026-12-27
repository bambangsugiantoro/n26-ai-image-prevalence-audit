import os,numpy as np,pandas as pd
from scipy.stats import ks_2samp
from v3_core import *
P=os.environ['PFX'];NREP=int(os.environ.get('NREP','100'));B=int(os.environ.get('B','1000'))
rng=np.random.default_rng(2)
n_=lambda Z:Z/np.linalg.norm(Z,axis=1,keepdims=True)
f=X(P,0,'fake');r0=X(P,0,'real');gen=f['gen'];G=sorted(set(gen));Xf=n_(f['X']);Xr=n_(r0['X'])
C={0:(Xr,Xf)}
for k in [1,2,3,4]: C[k]=(n_(X(P,k,'real')['X']),n_(X(P,k,'fake')['X']))
NR=20000;rows=[]
from scipy.stats import norm
def wilson(k,n,z=1.645):
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return max(0,c-h),min(1,c+h)
for rep in range(NREP):
    perm=rng.permutation(len(G));gtr=[G[i] for i in perm[:len(G)//2]];gte=[G[i] for i in perm[len(G)//2:]]
    ri=rng.permutation(len(Xr));Rtr,Rval,Rref,Rte=ri[:20000],ri[20000:28000],ri[28000:38000],ri[38000:]
    ftr=rng.permutation(np.where(np.isin(gen,gtr))[0]);k=int(.7*len(ftr));Ftr,Fval=ftr[:k],ftr[k:]
    S=fit(Xr[Rtr],Xf[Ftr],1.0)
    tp={g:(S(Xf[gen==g][:300])>0).mean() for g in gte};hard=sorted(gte,key=lambda g:tp[g])[:max(2,len(gte)//4)];Fo=np.where(np.isin(gen,hard))[0]
    sRv={c:S(C[c][0][Rval]) for c in range(5)};sFv={c:np.sort(S(C[c][1][Fval])) for c in range(5)};sRr={c:S(C[c][0][Rref]) for c in range(5)}
    GL={c:[np.sort(z) for g in gtr for z in [S(C[c][1][Fval[gen[Fval]==g]])] if len(z)>=30] for c in range(5)}
    for L in [1,2,3,4]:
        sRte=S(C[L][0][Rte]);sFo=S(C[L][1][Fo])
        for nref in [1000,10000]:
            ref=sRr[L][:nref];refs=np.sort(ref);ks=[ks_2samp(ref,sRv[c]).statistic for c in range(5)];ch=int(np.argmin(ks))
            for alpha in [0.01,0.05]:
                t=np.quantile(ref,1-alpha)
                for pi in [0.001,0.01,0.1]:
                    nf=max(2,int(round(pi/(1-pi)*NR)))
                    for d in range(4):
                        y=np.r_[np.zeros(NR),np.ones(nf)];s=np.r_[sRte[rng.choice(len(sRte),NR,replace=False)],sFo[rng.choice(len(sFo),nf,replace=nf>len(sFo))]];n=len(s);true=nf/n
                        ss=np.sort(s);q=(s>t).mean()
                        for nm,c in [('est',ch),('oracle',L),('clean',0)]:
                            fv=sFv[c];tpr=exc(fv,t);est=np.clip((q-alpha)/max(1e-6,tpr-alpha),0,1)
                            lo,hi,_,_=interval(refs,ss,alpha,B,rng,GL[c])
                            rows.append(dict(pfx=P,rep=rep,level=L,nref=nref,alpha=alpha,pi=pi,true=true,src=nm,est=est,lo=lo,hi=hi,cover=int(lo<=true<=hi),width=hi-lo,tpr=tpr,chan_ok=int(ch==L)))
                        # labelled-sample baselines (labels from the target stream); detector flags at threshold t
                        fl=(s>t).astype(float)
                        for nl in (200,1000):
                            li=rng.choice(n,nl,replace=False);m=np.ones(n,bool);m[li]=False
                            lo2,hi2=wilson(int(y[li].sum()),nl)
                            rows.append(dict(pfx=P,rep=rep,level=L,nref=nref,alpha=alpha,pi=pi,true=true,src='lab%d'%nl,est=y[li].mean(),lo=lo2,hi=hi2,cover=int(lo2<=true<=hi2),width=hi2-lo2,tpr=np.nan,chan_ok=np.nan))
                            th=fl[m].mean()+(y[li]-fl[li]).mean();se=np.sqrt(fl[m].var()/m.sum()+(y[li]-fl[li]).var()/nl)
                            lo3,hi3=max(0,th-1.645*se),min(1,th+1.645*se)
                            rows.append(dict(pfx=P,rep=rep,level=L,nref=nref,alpha=alpha,pi=pi,true=true,src='ppi%d'%nl,est=th,lo=lo3,hi=hi3,cover=int(lo3<=true<=hi3),width=hi3-lo3,tpr=np.nan,chan_ok=np.nan))
    if rep%10==0: print('rep',rep,flush=True)
D=pd.DataFrame(rows);D.to_csv('v3_gen_%s.csv'%P,index=False)
print(D.groupby(['src','nref','alpha']).cover.mean().unstack([1,2]).round(2).to_string())
print(D.groupby(['pi','src']).cover.mean().unstack().round(2).to_string());print(D.groupby(['pi','src']).width.mean().unstack().round(3).to_string());print('GEN_DONE',P)
