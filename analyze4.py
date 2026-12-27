import numpy as np,pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(2)
n_=lambda X:X/np.linalg.norm(X,axis=1,keepdims=True)
f=np.load('feat_fake.npz');r=np.load('feat_real.npz');gen=f['gen'];G=sorted(set(gen))
Xf=n_(f['X']);Xr=n_(r['X'])
LV={1:'featL1',2:'featL2',3:'featC',4:'featL4'}
C={0:(Xr,Xf)}
for k,v in LV.items(): C[k]=(n_(np.load(v+'_real.npz')['X']),n_(np.load(v+'_fake.npz')['X']))
PI=[0.001,0.01,0.1];NR=20000;rows=[];idrows=[]
def em(p,p0=0.5,it=200):
    pi=p0
    for _ in range(it):
        a=(pi/p0)*p;b=((1-pi)/(1-p0))*(1-p);pi=np.mean(a/(a+b+1e-12))
    return pi
for rep in range(6):
    perm=rng.permutation(len(G));gtr=[G[i] for i in perm[:len(G)//2]];gte=[G[i] for i in perm[len(G)//2:]]
    ri=rng.permutation(len(Xr));Rtr,Rval,Rref,Rte=ri[:20000],ri[20000:28000],ri[28000:38000],ri[38000:]
    ftr=rng.permutation(np.where(np.isin(gen,gtr))[0]);k=int(.7*len(ftr));Ftr,Fval=ftr[:k],ftr[k:];Fo=np.where(np.isin(gen,gte))[0]
    sc=StandardScaler().fit(np.vstack([Xr[Rtr],Xf[Ftr]]))
    clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.vstack([Xr[Rtr],Xf[Ftr]])),np.r_[np.zeros(len(Rtr)),np.ones(len(Ftr))])
    S=lambda X:clf.decision_function(sc.transform(X))
    sRv={c:S(C[c][0][Rval]) for c in range(5)};sFv={c:S(C[c][1][Fval]) for c in range(5)};sRr={c:S(C[c][0][Rref]) for c in range(5)}
    for L in [1,2,3,4]:
        sRte=S(C[L][0][Rte]);sFo=S(C[L][1][Fo])
        for nref in [1000,10000]:
            ref=sRr[L][:nref]
            ks=[ks_2samp(ref,sRv[c]).statistic for c in range(5)];ch=int(np.argmin(ks));idrows.append(dict(rep=rep,level=L,nref=nref,chosen=ch,correct=int(ch==L)))
            cfgs={'oracle':L,'est':ch,'off_lo':max(0,L-1),'off_hi':min(4,L+1),'clean':0}
            cal={}
            for nm,c in cfgs.items():
                pl=LogisticRegression(C=100,class_weight='balanced').fit(np.r_[ref,sFv[c]][:,None],np.r_[np.zeros(len(ref)),np.ones(len(sFv[c]))])
                cal[nm]=dict(fpr=(ref>0).mean(),tpr=(sFv[c]>0).mean(),pl=pl)
            for pi in PI:
                nf=max(2,int(round(pi/(1-pi)*NR)))
                for d in range(20):
                    s=np.r_[sRte[rng.choice(len(sRte),NR,replace=False)],sFo[rng.choice(len(sFo),nf,replace=nf>len(sFo))]];true=nf/len(s);cc=(s>0).mean()
                    row=dict(rep=rep,level=L,nref=nref,pi=pi,true=true,CC=cc)
                    for nm,c in cal.items():
                        row['BBSE_'+nm]=np.clip((cc-c['fpr'])/max(1e-6,c['tpr']-c['fpr']),0,1);row['EM_'+nm]=em(c['pl'].predict_proba(s[:,None])[:,1])
                    rows.append(row)
    print('rep',rep,flush=True)
D=pd.DataFrame(rows);D.to_csv('pilot4_results.csv',index=False)
I=pd.DataFrame(idrows);print('channel-ID accuracy by level,nref');print(I.groupby(['level','nref']).correct.mean().unstack().round(2).to_string())
ms=['CC']+[a+'_'+b for a in ['BBSE','EM'] for b in ['oracle','est','off_lo','off_hi','clean']]
O=D.groupby(['nref','level','pi'])[['true']+ms].mean().reset_index();O.to_csv('pilot4_summary.csv',index=False)
R=D.assign(**{m:(D[m]-D['true'])**2 for m in ms}).groupby(['nref','level','pi'])[ms].mean().pow(.5).add_suffix('_rmse').reset_index();R.to_csv('pilot4_rmse.csv',index=False)
pd.set_option('display.width',300,'display.max_columns',50);print(O.round(4).to_string());print('ANALYZE4_DONE')
