import numpy as np,pandas as pd,statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
from scipy.stats import norm,chi2
from pathlib import Path
from scipy.special import expit
from statsmodels.tools.numdiff import approx_fprime
class FastOrdered(OrderedModel):
 def score_obs(self, params):
  k=self.k_vars; X=np.asarray(self.exog); y=self.endog; cuts=self.transform_threshold_params(params); eta=X@params[:k]; a=expit(cuts[y]-eta); b=expit(cuts[y+1]-eta); pr=np.maximum(b-a,1e-15); fa=a*(1-a); fb=b*(1-b); G=np.zeros((len(y),4)); idx=np.arange(len(y)); mask=y<4; G[idx[mask],y[mask]]=fb[mask]/pr[mask]; mask=y>0; G[idx[mask],y[mask]-1]=-fa[mask]/pr[mask]; J=np.tril(np.ones((4,4))); J[:,1:]*=np.exp(params[k+1:]); return np.column_stack((X*((fa-fb)/pr)[:,None],G@J))
 def score(self,params): return self.score_obs(params).sum(0)
 def hessian(self,params): return approx_fprime(params,self.score,epsilon=1e-5,centered=True)

p=Path(__file__).resolve().parents[1]
cs=['Q2','Q6','Q7','Q8','Q9','Q14']; os=['Q23a','Q23b','Q23c','Q23d']
d=pd.read_excel(p/'data'/'final dataset.xlsx',usecols=['Q4','Q20']+cs+os);d=d[d.Q20.isin([1,2,3])];d=d[d.Q4.isin(d.Q4.value_counts()[lambda x:x>=30].index)]
rows=[];diag=[];threshold=[]
for o in os:
 t=d[d[o].isin(range(1,6))].dropna(subset=cs).copy(); X=pd.concat([(t.Q20==1).astype(float).rename('yes'),(t.Q20==2).astype(float).rename('no'),pd.get_dummies(t[cs+['Q4']].astype(str),drop_first=True,dtype=float)],axis=1); g=t.Q4.to_numpy(); y=t[o].astype(int).to_numpy();
 m=FastOrdered(y,X,distr='logit'); r=m.fit(method='bfgs',disp=False,maxiter=500,cov_type='cluster',cov_kwds={'groups':g}); print(o,len(t),r.mle_retvals['converged'],r.params.iloc[:2].tolist(),flush=True)
 for k in ['yes','no']:
  b=r.params[k]; se=r.bse[k];rows.append([o,k,len(t),len(set(g)),b,np.exp(b),np.exp(b-1.96*se),np.exp(b+1.96*se),r.pvalues[k],r.mle_retvals['converged']])
 # joint cluster sandwich across four cumulative binary fits, policy-specific equality tests
 Z=sm.add_constant(X).to_numpy(); influences=[]; bs=[]
 for j in range(1,5):
  f=sm.GLM((y>j).astype(int),Z,family=sm.families.Binomial()).fit(maxiter=100); mu=f.fittedvalues; bread=np.linalg.inv(Z.T@(Z*(mu*(1-mu))[:,None])); scores=Z*((y>j)-mu)[:,None]; S=np.array([scores[g==c].sum(0) for c in np.unique(g)]); infl=S@bread[:,1:3]; infl*=np.sqrt(len(set(g))/(len(set(g))-1)*(len(y)-1)/(len(y)-Z.shape[1])); influences.append(infl);bs.append(f.params[1:3]);
  for k in range(2):
   b=f.params[k+1];se=np.sqrt((infl[:,k]**2).sum());threshold.append([o,['yes','no'][k],j,b,np.exp(b),np.exp(b-1.96*se),np.exp(b+1.96*se),2*norm.sf(abs(b/se)),f.converged])
 B=np.array(bs); I=np.stack(influences,axis=1)
 for k in range(2):
  v=B[1:,k]-B[0,k]; A=I[:,1:,k]-I[:,0:1,k]; V=A.T@A; stat=v@np.linalg.pinv(V)@v;diag.append([o,['yes','no'][k],stat,3,chi2.sf(stat,3)])
 print('diagnostics',diag[-2:],flush=True)
 for data,cols,name in [(rows,['outcome','contrast','n','countries','b','OR','lo','hi','p','converged'],'ordinal'),(diag,['outcome','contrast','wald','df','p'],'diagnostics'),(threshold,['outcome','contrast','threshold','b','OR','lo','hi','p','converged'],'thresholds')]:
  a=pd.DataFrame(data,columns=cols);a['holm']=multipletests(a.p,method='holm')[1];a.to_csv(p/'results'/f'obs12_complete_{name}.csv',index=False)
