from pathlib import Path
import pandas as pd,numpy as np,statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
D=pd.read_excel(str(Path(__file__).resolve().parents[1] / 'data' / 'final dataset.xlsx'))
D=D[D.Q20.isin([1,2,3])].copy();D['policy']=pd.Categorical(D.Q20.map({1:'yes',2:'no',3:'unknown'}),categories=['unknown','no','yes'])
controls=['Q2','Q6','Q7','Q8','Q9','Q14']; outcomes=['Q23a','Q23b','Q23c','Q23d']
rows=[]
def run(label,threshold,drop_largest=False,with_controls=True,binary=False):
 v=D[D.Q4.isin(D.Q4.value_counts()[lambda x:x>=threshold].index)].copy()
 if drop_largest:
  v=v[v.Q4!=D.Q4.value_counts().index[0]]
 for o in outcomes:
  cols=['Q4',o]+(controls if with_controls else [])
  t=v[v[o].isin([1,2,3,4,5])].dropna(subset=cols).copy()
  t['y']=(t[o]>=4).astype(int) if binary else t[o]
  terms=' + '.join(['C(policy, Treatment(reference="unknown"))']+(['C('+c+')' for c in controls] if with_controls else [])+['C(Q4)'])
  try:
   if binary:
    import statsmodels.api as sm
    m=smf.glm('y ~ '+terms,data=t,family=sm.families.Binomial()).fit(cov_type='cluster',cov_kwds={'groups':t.Q4},maxiter=70)
   else:m=smf.ols('y ~ '+terms,data=t).fit(cov_type='cluster',cov_kwds={'groups':t.Q4})
   for grp in ['yes','no']:
    k=[x for x in m.params.index if 'policy' in x and '[T.'+grp+']' in x][0]
    lo,hi=m.conf_int().loc[k]; rows.append(dict(spec=label,outcome=o,contrast=grp+'_vs_unknown',n=len(t),countries=t.Q4.nunique(),estimate=m.params[k],ci_low=lo,ci_high=hi,p=m.pvalues[k],odds_ratio=np.exp(m.params[k]) if binary else np.nan))
  except Exception as e: print('ERROR',label,o,str(e),flush=True)
 print('DONE',label,flush=True)
run('primary_30',30)
run('country_min_100',100)
run('exclude_largest_country',30,True)
run('no_student_covariates',30,False,False)
run('binary_agreement',30,False,True,True)
r=pd.DataFrame(rows);r['p_holm']=np.nan
for spec,g in r.groupby('spec'):
 idx=g.index;r.loc[idx,'p_holm']=multipletests(g.p,method='holm')[1]
r.to_csv(str(Path(__file__).resolve().parents[1] / 'results' / 'country_of_study_regression.csv'),index=False)
print(r.round(4).to_string(index=False))
print('MISSING Q20',D.Q20.notna().sum(), 'TOTAL',len(pd.read_excel(str(Path(__file__).resolve().parents[1] / 'data' / 'final dataset.xlsx'))))
