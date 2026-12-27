import os,numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
D=os.path.expanduser('~/deepfake_prev/');OUT=os.path.expanduser('~/deepfake_prev_n26_v2/ctrl_raise/');P=os.environ['PFX']
VARS=['native','r1024_lanczos','r640_lanczos','r640_bicubic','r640_area','j95_native','j75_native','r640_lanczos_j95']
def X(L,k,d=D): return np.load(d+P+'featL%d_%s.npz'%(L,k))['X']
rng=np.random.default_rng(0)
R0=X(0,'real');F0=X(0,'fake')
pr=rng.permutation(len(R0));ptr,pref,pte=pr[:20000],pr[20000:30000],pr[30000:50000]
pf=rng.permutation(len(F0));ftr,fte=pf[:60000],pf[60000:80000]
sc=StandardScaler().fit(np.r_[R0[ptr],F0[ftr]])
clf=LogisticRegression(C=1.0,max_iter=300,class_weight='balanced').fit(sc.transform(np.r_[R0[ptr],F0[ftr]]),np.r_[np.zeros(len(ptr)),np.ones(len(ftr))])
S=lambda A:clf.decision_function(sc.transform(A))
rows=[]
for L in range(5):
    Rc,Fc=X(L,'real'),X(L,'fake')
    sref=S(Rc[pref]);stest=S(Rc[pte]);sfake=S(Fc[fte])
    for v,d in [(v,OUT) for v in VARS]+[('raise',D),('raise640',D)]:
        s=S(X(L,v,d))
        for a in (0.01,0.05):
            t=np.quantile(sref,1-a);fc=(stest>t).mean();ff=(s>t).mean()
            rows.append(dict(pfx=P,variant=v,level=L,alpha=a,n=len(s),fpr_coco=round(fc,4),fpr_ctrl=round(ff,4),ratio=round(ff/max(fc,1e-9),2),tpr=round((sfake>t).mean(),3)))
R=pd.DataFrame(rows);R.to_csv(OUT+'n26v2_ctrlraise_'+P+'.csv',index=False);print(R.to_string(index=False),flush=True)
