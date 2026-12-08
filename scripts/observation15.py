import pandas as pd,numpy as np,statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from pathlib import Path
p=Path(__file__).resolve().parents[1]
cs=['Q2','Q6','Q7','Q8','Q9','Q14']; os=['Q23a','Q23b','Q23c','Q23d']
d=pd.read_excel(p/'data'/'final dataset.xlsx',usecols=['Q4','Q20']+cs+os);d=d[d.Q20.isin([1,2,3])];d=d[d.Q4.isin(d.Q4.value_counts()[lambda x:x>=30].index)]
rows=[]
for o in os:
 t=d[d[o].isin(range(1,6))].dropna(subset=cs).copy(); X=sm.add_constant(pd.concat([(t.Q20==1).astype(float).rename('yes'),(t.Q20==2).astype(float).rename('no'),pd.get_dummies(t[cs+['Q4']].astype(str),drop_first=True,dtype=float)],axis=1));m=sm.OLS(t[o],X).fit(cov_type='cluster',cov_kwds={'groups':t.Q4})
 for label,a,b in [('yes_vs_unknown',1,0),('no_vs_unknown',0,1),('yes_vs_no',1,-1)]:
  c=np.zeros(X.shape[1]);c[1:3]=[a,b];r=m.t_test(c);lo,hi=r.conf_int()[0];rows.append([o,label,len(t),t.Q4.nunique(),float(r.effect.item()),float(r.sd.item()),lo,hi,float(r.pvalue),m.rsquared])
r=pd.DataFrame(rows,columns=['outcome','contrast','n','countries','b','se','lo','hi','p','r2']);r['holm12']=multipletests(r.p,method='holm')[1];r.to_csv(p/'results'/'obs15_primary_contrasts.csv',index=False);print(r.to_string(index=False))
