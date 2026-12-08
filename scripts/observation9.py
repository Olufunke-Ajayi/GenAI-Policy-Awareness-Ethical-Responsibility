import pandas as pd,numpy as np,statsmodels.formula.api as smf,statsmodels.api as sm
from pathlib import Path
p=Path(__file__).resolve().parents[1]
D=pd.read_excel(p/'data'/'final dataset.xlsx',usecols=lambda c:c in ['Q2','Q3','Q4','Q6','Q7','Q8','Q9','Q10','Q11','Q13a','Q14','Q15','Q20','Q23a','Q23b','Q23c','Q23d']); D['R']=D.Q20.isin([1,2,3]).astype(int)
print(pd.crosstab(D.Q13a.fillna(-99),D.R)); U=D[D.Q13a==1].copy(); controls=['Q2','Q6','Q7','Q8','Q9','Q14']; outs=['Q23a','Q23b','Q23c','Q23d']; print('codes',[(c,D[c].value_counts().to_dict()) for c in controls]); rows=[]
for c in controls+['Q10','Q11','Q15']:
 for k,g in U.groupby('R'):
  for v,n in g[c].fillna(-99).value_counts().items(): rows.append([c,v,k,n,n/len(g)])
a=pd.DataFrame(rows,columns=['variable','code','responded','n','proportion']); a.to_csv(p/'results'/'obs9_characteristics.csv',index=False); print(a.pivot(index=['variable','code'],columns='responded',values='proportion').round(4).to_string());  U['Q3']=pd.to_numeric(U.Q3,errors='coerce'); U.loc[~U.Q3.between(18,100),'Q3']=np.nan; print('age',U.groupby('R').Q3.agg(['count','mean','std'])); print('outcomes',U.groupby('R')[outs].count()); print('country missing',U.groupby('R').Q4.apply(lambda x:x.isna().sum())); C=U.groupby('Q4').R.agg(['size','sum']); C['missing']=C['size']-C['sum']; C['rate']=C.missing/C['size']; C.to_csv(p/'results'/'obs9_countries.csv'); V=C[C['sum']>=30]; print('countries',len(C),len(V),V.rate.describe(),V.sort_values('rate').iloc[[0,1,-3,-2,-1]]); print('flow',V['sum'].sum());
# response propensity among confirmed users in primary countries with observed controls; regularized not needed if country has all responses? use country-specific empirical rates plus covariate GLM, exclude no variation countries from propensity fit? use pooled logistic with country FE, clipping probabilities for numerical stability.
del C
T=U[U.Q4.isin(V.index)].dropna(subset=controls).copy(); f=' + '.join('C('+c+')' for c in controls+['Q4']); m=smf.glm('R ~ '+f,T,family=sm.families.Binomial()).fit(maxiter=100); T['prob']=m.predict(T); print('propensity',len(T),T.R.sum(),T.prob.describe(),m.converged); rows=[]
for o in outs:
 t=T[(T.R==1)&T[o].isin([1,2,3,4,5])].copy(); t['policy']=pd.Categorical(t.Q20,categories=[3,1,2]); t['w']=1/t.prob; print(o,len(t),t.Q4.nunique(),t.w.max(),t.w.quantile(.99));
 for label,w in [('unweighted',np.ones(len(t))),('weighted',t.w)]:
  fit=smf.wls(o+' ~ C(policy) + '+f,t,weights=w).fit(cov_type='cluster',cov_kwds={'groups':t.Q4});
  for k in ['C(policy)[T.1]','C(policy)[T.2]']:
   lo,hi=fit.conf_int().loc[k]; rows.append([o,label,k,len(t),fit.params[k],lo,hi,fit.pvalues[k]])
r=pd.DataFrame(rows,columns=['outcome','model','contrast','n','b','lo','hi','p']); from statsmodels.stats.multitest import multipletests
r['holm']=r.groupby('model').p.transform(lambda x:multipletests(x,method='holm')[1]);r.to_csv(p/'results'/'obs9_regression.csv',index=False); print(r.round(5).to_string(index=False))
