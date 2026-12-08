import pandas as pd,numpy as np,statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from pathlib import Path
p=Path(__file__).resolve().parents[1]
base=['Q2','Q6','Q7','Q8','Q9','Q14']; extra=['Q3','Q10','Q11','Q15']; outcomes=['Q23a','Q23b','Q23c','Q23d']
d=pd.read_excel(p/'data'/'final dataset.xlsx',usecols=['Q4','Q20']+base+extra+outcomes);d=d[d.Q20.isin([1,2,3])].copy();d=d[d.Q4.isin(d.Q4.value_counts()[lambda x:x>=30].index)].copy();d.Q3=pd.to_numeric(d.Q3,errors='coerce');d.loc[~d.Q3.between(18,100),'Q3']=np.nan
print(pd.crosstab(d.Q8,d.Q9,dropna=False),flush=True)
print('missing',d[base+extra].isna().sum(),flush=True)
specs={'primary':base,'matched_primary':base,'no_first_year':[x for x in base if x!='Q9'],'no_version':[x for x in base if x!='Q14'],'expanded_background':base+extra[:3],'expanded_usage':base+extra,'background_only':[x for x in base if x!='Q14']+extra[:3]}
rows=[]
for o in outcomes:
 for name,cs in specs.items():
  t=d[d[o].isin([1,2,3,4,5])].dropna(subset=base if name=='primary' else base+extra).copy()
  X=pd.concat([(t.Q20==1).astype(float).rename('yes'),(t.Q20==2).astype(float).rename('no'),pd.get_dummies(t[[c for c in cs if c!='Q3']+['Q4']].astype(str),drop_first=True,dtype=float)],axis=1)
  if 'Q3' in cs:X['age']=t.Q3
  m=sm.OLS(t[o],sm.add_constant(X)).fit(cov_type='cluster',cov_kwds={'groups':t.Q4});
  for k in ['yes','no']:
   lo,hi=m.conf_int().loc[k];rows.append([name,o,k,len(t),t.Q4.nunique(),m.params[k],lo,hi,m.pvalues[k],m.rsquared])
  print(name,o,len(t),m.params[['yes','no']].round(4).tolist(),flush=True)
r=pd.DataFrame(rows,columns=['spec','outcome','contrast','n','countries','b','lo','hi','p','r2']);r['holm']=r.groupby('spec').p.transform(lambda x:multipletests(x,method='holm')[1]);r.to_csv(p/'results'/'obs11_covariates.csv',index=False)
