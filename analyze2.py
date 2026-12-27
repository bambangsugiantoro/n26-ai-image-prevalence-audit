import numpy as np,collections,pandas as pd,sys
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(0)
f=np.load('feat_fake.npz');r=np.load('feat_real.npz')
Xf=f['X']/np.linalg.norm(f['X'],axis=1,keepdims=True);Xr=r['X']/np.linalg.norm(r['X'],axis=1,keepdims=True)
gen=f['gen'];fc=np.load('featC_fake.npz');rc=np.load('featC_real.npz');XfC=fc['X']/np.linalg.norm(fc['X'],axis=1,keepdims=True);XrC=rc['X']/np.linalg.norm(rc['X'],axis=1,keepdims=True);assert len(XfC)==len(Xf) and len(XrC)==len(Xr);G=sorted(set(gen));c=collections.Counter(gen)
print('real',Xr.shape,'fake',Xf.shape,'ngen',len(G));print(sorted(c.items(),key=lambda a:-a[1]),flush=True)
PI=[0.001,0.005,0.01,0.05,0.1,0.3,0.5];NR=20000;rows=[]
def em(p,p0=0.5,it=200):
    pi=p0
    for _ in range(it):
        a=(pi/p0)*p;b=((1-pi)/(1-p0))*(1-p);pi=np.mean(a/(a+b+1e-12))
    return pi
for rep in range(10):
    perm=rng.permutation(len(G));gtr=[G[i] for i in perm[:len(G)//2]];gte=[G[i] for i in perm[len(G)//2:]]
    ri=rng.permutation(len(Xr));Rtr,Rval,Rref,Rte=ri[:20000],ri[20000:28000],ri[28000:38000],ri[38000:]
    ftr=np.where(np.isin(gen,gtr))[0];ftr=rng.permutation(ftr);k=int(.7*len(ftr));Ftr,Fval=ftr[:k],ftr[k:]
    Fte_ood=np.where(np.isin(gen,gte))[0]
    sc=StandardScaler().fit(np.vstack([Xr[Rtr],Xf[Ftr]]))
    clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.vstack([Xr[Rtr],Xf[Ftr]])),np.r_[np.zeros(len(Rtr)),np.ones(len(Ftr))])
    S=lambda X:clf.decision_function(sc.transform(X))
    sRval,sFval,sRref=S(Xr[Rval]),S(Xf[Fval]),np.sort(S(Xr[Rref]));sRte=S(XrC[Rte]);sFood=S(XfC[Fte_ood]);sFin=S(XfC[Fval])
    fpr=(sRval>0).mean();tpr=(sFval>0).mean()
    from sklearn.metrics import roc_auc_score
    auc_in=roc_auc_score(np.r_[np.zeros(len(sRte)),np.ones(len(sFin))],np.r_[sRte,sFin]);auc_ood=roc_auc_score(np.r_[np.zeros(len(sRte)),np.ones(len(sFood))],np.r_[sRte,sFood])
    tgrid=np.quantile(sRref,np.linspace(0.5,0.9999,60))
    for setting,sF in [('ood',sFood),('indist',sFin)]:
      for pi in PI:
        nf=max(2,int(round(pi/(1-pi)*NR)))
        for d in range(20):
            s=np.r_[sRte[rng.choice(len(sRte),NR,replace=False)],sF[rng.choice(len(sF),nf,replace=nf>len(sF))]];n=len(s);true=nf/n
            cc=(s>0).mean();acc=np.clip((cc-fpr)/(tpr-fpr),0,1)
            p=1/(1+np.exp(-s));e=em(p)
            tail=lambda t:(s>t).mean()-(1-np.searchsorted(sRref,t,side='right')/len(sRref))
            lb=max(0,max(tail(t) for t in tgrid))
            ppv=((s>0)&(np.arange(n)>=NR)).sum()/max(1,(s>0).sum())
            rows.append(dict(rep=rep,setting=setting,pi=pi,true=true,CC=cc,BBSE=acc,EM=e,RealRefLB=lb,PPV=ppv,tpr=tpr,fpr=fpr,auc=auc_in if setting=='indist' else auc_ood))
    print('rep',rep,'auc_in',round(auc_in,3),'auc_ood',round(auc_ood,3),'fpr',round(fpr,4),'tpr_val',round(tpr,3),'tpr_ood',round((sFood>0).mean(),3),flush=True)
D=pd.DataFrame(rows);D.to_csv('pilot2_results.csv',index=False)
out=[]
for (st,pi),g in D.groupby(['setting','pi']):
    t=g['true'].mean();row=dict(setting=st,pi=pi,true=t,PPV=g.PPV.mean(),auc=g.auc.mean())
    for m in ['CC','BBSE','EM','RealRefLB']:
        row[m+'_mean']=g[m].mean();row[m+'_relbias%']=100*(g[m].mean()-t)/t;row[m+'_rmse']=np.sqrt(((g[m]-g['true'])**2).mean())
    out.append(row)
O=pd.DataFrame(out);pd.set_option('display.width',250,'display.max_columns',40);print(O.round(4).to_string())
O.to_csv('pilot2_summary.csv',index=False);print('ANALYZE_DONE')
