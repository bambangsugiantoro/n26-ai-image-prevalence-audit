import os,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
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
    Rc,Fc,Ff=X(L,'real'),X(L,'fake'),X(L,os.environ['SRC'])
    sref,stest,sfl,sfake=S(Rc[pref]),S(Rc[pte]),S(Ff),S(Fc[fte])
    auc=roc_auc_score(np.r_[np.zeros(len(stest)),np.ones(len(sfl))],np.r_[stest,sfl])
    for a in (0.01,0.05):
        t=np.quantile(sref,1-a);tpr=(sfake>t).mean();fc=(stest>t).mean();ff=(sfl>t).mean()
        rows.append(dict(pfx=P,level=L,alpha=a,fpr_coco=round(fc,4),fpr_f30k=round(ff,4),tpr=round(tpr,3),auc_coco_vs_f30k=round(auc,3),bias_pi=round((ff-a)/(tpr-a),4)))
D=pd.DataFrame(rows);print(D.to_string(index=False),flush=True);D.to_csv(P+'ctrl_'+os.environ['SRC']+'.csv',index=False)
