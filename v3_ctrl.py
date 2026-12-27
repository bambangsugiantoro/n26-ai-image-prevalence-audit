import os,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from v3_core import *
P=os.environ['PFX'];rng=np.random.default_rng(0)
def have(L,k): return os.path.exists(P+'featL%d_%s.npz'%(L,k))
R0=X(P,0,'real')['X'];F0=X(P,0,'fake')['X']
pr=rng.permutation(len(R0));ptr,pref,pte=pr[:20000],pr[20000:30000],pr[30000:50000]
pf=rng.permutation(len(F0));ftr,fte=pf[:60000],pf[60000:80000]
A0=X(P,0,'f30k')['X'];pa=rng.permutation(len(A0));atr,aref,ate=pa[:16000],pa[16000:21000],pa[21000:]
modes={'COCO':(R0[ptr],'real',pref,pte),'F30K':(A0[atr],'f30k',aref,ate)}
rows=[]
for trn,(Rtr,key,iref,ite) in modes.items():
    S=fit(Rtr,F0[ftr],1.0)
    for L in range(5):
        base={'COCO':X(P,L,'real')['X'],'F30K':X(P,L,'f30k')['X']}[trn]
        sref=S(base[iref]);stest=S(base[ite]);sfake=S(X(P,L,'fake')['X'][fte])
        tg={'f30k':'F30K','real':'COCO'}
        targets=[]
        if trn=='COCO': targets=[('f30k',X(P,L,'f30k')['X'])]
        else: targets=[('coco',X(P,L,'real')['X'][pte])]
        for tag in ('raise','raise640'):
            if have(L,tag): targets.append((tag,X(P,L,tag)['X']))
        for nm,Z in targets:
            sz=S(Z);auc=roc_auc_score(np.r_[np.zeros(len(stest)),np.ones(len(sz))],np.r_[stest,sz])
            for a in (0.01,0.05):
                t=np.quantile(sref,1-a);tpr=(sfake>t).mean();fpr=(sz>t).mean();ftest=(stest>t).mean()
                rows.append(dict(pfx=P,train_real=trn,target=nm,level=L,alpha=a,fpr_train_src=round(ftest,4),fpr_target=round(fpr,4),tpr=round(tpr,3),auc=round(auc,3),auc_dev=round(abs(auc-.5),3),bias_pi=round((fpr-a)/(tpr-a),4),flag_old=int(fpr>2*a or auc>0.6),flag_new=int(fpr>2*a or abs(auc-.5)>0.1),n_target=len(sz)))
D=pd.DataFrame(rows);D.to_csv('v3_ctrl_%s.csv'%P,index=False)
print(D[(D.alpha==0.01)].to_string(index=False));print('CTRL_DONE',P)
