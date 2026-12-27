import numpy as np,pandas as pd,collections
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
rng=np.random.default_rng(1)
n_=lambda X:X/np.linalg.norm(X,axis=1,keepdims=True)
f=np.load('feat_fake.npz');r=np.load('feat_real.npz');gen=f['gen'];G=sorted(set(gen))
Xf=n_(f['X']);Xr=n_(r['X'])
LV={1:'featL1',2:'featL2',3:'featC',4:'featL4'}
C={k:(n_(np.load(v+'_real.npz')['X']),n_(np.load(v+'_fake.npz')['X'])) for k,v in LV.items()}
PI=[0.001,0.01,0.1];NR=20000;rows=[]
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
    cal={}
    for L in [0,1,2,3,4]:
        XR,XF=(Xr,Xf) if L==0 else C[L]
        sRv,sFv,sRf=S(XR[Rval]),S(XF[Fval]),np.sort(S(XR[Rref]))
        pl=LogisticRegression(C=100,class_weight='balanced').fit(np.r_[sRv,sFv][:,None],np.r_[np.zeros(len(sRv)),np.ones(len(sFv))])
        cal[L]=dict(fpr=(sRv>0).mean(),tpr=(sFv>0).mean(),ref=sRf,pl=pl)
    for L in [1,2,3,4]:
        XR,XF=C[L];sRte=S(XR[Rte]);sFo=S(XF[Fo])
        for pi in PI:
            nf=max(2,int(round(pi/(1-pi)*NR)))
            for d in range(20):
                s=np.r_[sRte[rng.choice(len(sRte),NR,replace=False)],sFo[rng.choice(len(sFo),nf,replace=nf>len(sFo))]];true=nf/len(s)
                cc=(s>0).mean();row=dict(rep=rep,level=L,pi=pi,true=true,CC=cc)
                for name,j in [('clean',0),('matched',L),('mism',max(0,L-1))]:
                    c=cal[j];row['BBSE_'+name]=np.clip((cc-c['fpr'])/max(1e-6,c['tpr']-c['fpr']),0,1)
                    row['EM_'+name]=em(c['pl'].predict_proba(s[:,None])[:,1])
                    ref=c['ref'];tg=np.quantile(ref,np.linspace(0.5,0.9999,60))
                    row['LB_'+name]=max(0,max((s>t).mean()-(1-np.searchsorted(ref,t,side='right')/len(ref)) for t in tg))
                rows.append(row)
    print('rep',rep,'fpr per level',[round(cal[L]['fpr'],3) for L in range(5)],flush=True)
D=pd.DataFrame(rows);D.to_csv('pilot3_results.csv',index=False)
ms=['CC']+[a+'_'+b for a in ['BBSE','EM','LB'] for b in ['clean','matched','mism']]
O=D.groupby(['level','pi'])[['true']+ms].mean().reset_index()
R=D.assign(**{m:(D[m]-D['true'])**2 for m in ms}).groupby(['level','pi'])[ms].mean().pow(.5).add_suffix('_rmse').reset_index()
O=O.merge(R);O.to_csv('pilot3_summary.csv',index=False);pd.set_option('display.width',300,'display.max_columns',50);print(O.round(4).to_string());print('ANALYZE3_DONE')
