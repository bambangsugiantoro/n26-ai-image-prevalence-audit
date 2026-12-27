import os,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
P=os.environ['PFX'];rng=np.random.default_rng(0)
def X(L,k): return np.load(P+'featL%d_%s.npz'%(L,k))['X']
R0=X(0,'real');F0=X(0,'fake')
pr=rng.permutation(len(R0));ptr,pref,pte=pr[:20000],pr[20000:30000],pr[30000:50000]
pf=rng.permutation(len(F0));ftr,fte=pf[:60000],pf[60000:80000]
sc=StandardScaler().fit(np.r_[R0[ptr],F0[ftr]])
clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.r_[R0[ptr],F0[ftr]]),np.r_[np.zeros(len(ptr)),np.ones(len(ftr))])
S=lambda A:clf.decision_function(sc.transform(A))
rows=[]
for L in range(5):
    Rc,Fc,Ff=X(L,'real'),X(L,'fake'),X(L,'f30k')
    q=rng.permutation(len(Ff));fr,ft=q[:len(q)//2],q[len(q)//2:]
    sC,sCt,sFr,sFt,sfake=S(Rc[pref]),S(Rc[pte]),S(Ff[fr]),S(Ff[ft]),S(Fc[fte])
    for a in (0.01,0.05):
        for name,ref in (('coco',sC),('f30k',sFr),('mix',np.r_[sC[:len(sFr)],sFr])):
            t=np.quantile(ref,1-a);tpr=(sfake>t).mean()
            rows.append(dict(pfx=P,level=L,alpha=a,ref=name,fpr_coco=round((sCt>t).mean(),4),fpr_f30k=round((sFt>t).mean(),4),tpr=round(tpr,3)))
D=pd.DataFrame(rows);print(D.to_string(index=False),flush=True);D.to_csv(P+'ctrl_g.csv',index=False)
