import os;P=os.environ['PFX']
import numpy as np,pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(2)
n_=lambda X:X/np.linalg.norm(X,axis=1,keepdims=True)
f=np.load(P+'featL0_fake.npz');r=np.load(P+'featL0_real.npz');gen=f['gen'];G=sorted(set(gen))
Xf=n_(f['X']);Xr=n_(r['X'])
LV={k:P+'featL%d'%k for k in [1,2,3,4]}
C={0:(Xr,Xf)}
for k,v in LV.items(): C[k]=(n_(np.load(v+'_real.npz')['X']),n_(np.load(v+'_fake.npz')['X']))
PI=[0.001,0.01,0.1];NR=20000;rows=[];idrows=[];B=150
for rep in range(20):
    perm=rng.permutation(len(G));gtr=[G[i] for i in perm[:len(G)//2]];gte=[G[i] for i in perm[len(G)//2:]]
    ri=rng.permutation(len(Xr));Rtr,Rval,Rref,Rte=ri[:20000],ri[20000:28000],ri[28000:38000],ri[38000:]
    ftr=rng.permutation(np.where(np.isin(gen,gtr))[0]);k=int(.7*len(ftr));Ftr,Fval=ftr[:k],ftr[k:];Fo=np.where(np.isin(gen,gte))[0]
    sc=StandardScaler().fit(np.vstack([Xr[Rtr],Xf[Ftr]]))
    clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.vstack([Xr[Rtr],Xf[Ftr]])),np.r_[np.zeros(len(Rtr)),np.ones(len(Ftr))])
    S=lambda X:clf.decision_function(sc.transform(X))
    tp={g:(S(Xf[gen==g][:300])>0).mean() for g in gte};hard=sorted(gte,key=lambda g:tp[g])[:max(2,len(gte)//4)];Fo=np.where(np.isin(gen,hard))[0];print('hard gens',[(g,round(tp[g],3)) for g in hard],flush=True)
    sRv={c:S(C[c][0][Rval]) for c in range(5)};sFv={c:np.sort(S(C[c][1][Fval])) for c in range(5)};sRr={c:S(C[c][0][Rref]) for c in range(5)}
    GL={c:[np.sort(z) for g in gtr for z in [S(C[c][1][Fval[gen[Fval]==g]])] if len(z)>=30] for c in range(5)}
    for L in [1,2,3,4]:
        sRte=S(C[L][0][Rte]);sFo=S(C[L][1][Fo])
        for nref in [1000,10000]:
            ref=sRr[L][:nref];ks=[ks_2samp(ref,sRv[c]).statistic for c in range(5)];ch=int(np.argmin(ks))
            for alpha in [0.01,0.05]:
                t=np.quantile(ref,1-alpha)
                for pi in PI:
                    nf=max(2,int(round(pi/(1-pi)*NR)))
                    for d in range(16):
                        s=np.r_[sRte[rng.choice(len(sRte),NR,replace=False)],sFo[rng.choice(len(sFo),nf,replace=nf>len(sFo))]];n=len(s);true=nf/n
                        ss=np.sort(s);q=(s>t).mean()
                        for nm,c in [('est',ch),('oracle',L),('clean',0)]:
                            fv=sFv[c];m=len(fv);tpr=1-np.searchsorted(fv,t,side='right')/m
                            est=np.clip((q-alpha)/max(1e-6,tpr-alpha),0,1)
                            refs=np.sort(ref);tb=np.quantile(rng.choice(ref,(B,len(ref))),1-alpha,axis=1)
                            qb=rng.binomial(n,q,B)/n
                            tprb=rng.binomial(m,1-np.searchsorted(fv,tb,side='right')/m)/m
                            # test exceedance at resampled threshold
                            qb2=(n-np.searchsorted(ss,tb,side='right'))/n
                            qb=np.where(qb2>=0,rng.binomial(n,np.clip(qb2,0,1))/n,qb)
                            TG=np.array([1-np.searchsorted(z,tb,side='right')/len(z) for z in GL[c]]);tmin,tmax=TG.min(0),TG.max(0);elo=np.clip((qb-alpha)/np.maximum(1e-6,tmax-alpha),0,1);ehi=np.clip((qb-alpha)/np.maximum(1e-6,tmin-alpha),0,1);lo=np.quantile(elo,0.05);hi=np.quantile(ehi,0.95)
                            rows.append(dict(rep=rep,level=L,nref=nref,alpha=alpha,pi=pi,true=true,src=nm,est=est,lo=lo,hi=hi,cover=int(lo<=true<=hi),width=hi-lo,tpr=tpr,chan_ok=int(ch==L)))
    print('rep',rep,flush=True)
D=pd.DataFrame(rows);D.to_csv(P+'pilot7r20_results.csv',index=False)
O=D.groupby(['nref','alpha','level','pi','src']).agg(true=('true','mean'),est=('est','mean'),cover=('cover','mean'),width=('width','mean')).reset_index()
O.to_csv(P+'pilot7r20_summary.csv',index=False)
print('overall coverage by src,nref,alpha');print(D.groupby(['src','nref','alpha']).cover.mean().unstack([1,2]).round(2).to_string())
print('coverage by pi');print(D.groupby(['pi','src']).cover.mean().unstack().round(2).to_string())
print(O[(O.src=='est')&(O.nref==1000)&(O.alpha==0.01)].round(4).to_string());print('ANALYZE7_DONE')
