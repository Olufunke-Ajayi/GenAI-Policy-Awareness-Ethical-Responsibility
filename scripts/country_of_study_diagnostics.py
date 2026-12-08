from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import chi2_contingency
D=pd.read_excel(str(Path(__file__).resolve().parents[1] / 'data' / 'final dataset.xlsx')); outs=['Q23a','Q23b','Q23c','Q23d']; controls=['Q2','Q6','Q7','Q8','Q9','Q14']
D=D[D.Q20.isin([1,2,3])].copy(); eligible=D.Q4.value_counts();D=D[D.Q4.isin(eligible[eligible>=30].index)].copy()
rows=[]
for o in outs:
 v=D[o].isin([1,2,3,4,5]);complete=v&D[controls].notna().all(axis=1)
 tab=pd.crosstab(D.Q20,complete);chi,p,_,_=chi2_contingency(tab)
 rows.append(dict(outcome=o,eligible=len(D),valid_outcome=int(v.sum()),complete_case=int(complete.sum()),excluded=int((~complete).sum()),complete_pct=round(complete.mean()*100,2),missingness_by_policy_p=p,complete_yes=round(complete[D.Q20==1].mean()*100,2),complete_no=round(complete[D.Q20==2].mean()*100,2),complete_unknown=round(complete[D.Q20==3].mean()*100,2)))
R=pd.DataFrame(rows);R.to_csv(str(Path(__file__).resolve().parents[1] / 'results' / 'country_of_study_missingness.csv'),index=False);print('MISSINGNESS');print(R.to_string(index=False))
# Country heterogeneity of raw yes vs unknown mean difference, countries with >=20 in each group
rr=[]
for o in outs:
 for country,g in D.groupby('Q4'):
  a=g.loc[(g.Q20==1)&g[o].isin([1,2,3,4,5]),o];b=g.loc[(g.Q20==3)&g[o].isin([1,2,3,4,5]),o]
  if len(a)<20 or len(b)<20:continue
  diff=a.mean()-b.mean();se=np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))
  rr.append(dict(outcome=o,country=country,n_yes=len(a),n_unknown=len(b),difference=diff,se=se))
H=pd.DataFrame(rr);H.to_csv(str(Path(__file__).resolve().parents[1] / 'results' / 'country_of_study_comparisons.csv'),index=False)
print('COUNTRY HETEROGENEITY raw differences (NOT covariate adjusted)')
for o,g in H.groupby('outcome'):
 print(o,'countries',len(g),'positive',sum(g.difference>0),'negative',sum(g.difference<0),'median',round(g.difference.median(),3),'range',round(g.difference.min(),3),round(g.difference.max(),3))
