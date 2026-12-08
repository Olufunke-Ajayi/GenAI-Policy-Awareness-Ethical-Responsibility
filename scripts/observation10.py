import pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parents[1]
cols=['Q2','Q3','Q4','Q6','Q7','Q8','Q9','Q10','Q11','Q14','Q15','Q20','Q23a','Q23b','Q23c','Q23d']
d=pd.read_excel(p/'data'/'final dataset.xlsx',usecols=cols); d=d[d.Q20.isin([1,2,3])].copy(); d['Q3']=pd.to_numeric(d.Q3,errors='coerce'); d.loc[~d.Q3.between(18,100),'Q3']=float('nan'); controls=['Q2','Q6','Q7','Q8','Q9','Q14']; countries=d.Q4.value_counts(); e=d[d.Q4.isin(countries[countries>=30].index)]; c=e.dropna(subset=controls); groups={'All':d,'Yes':d[d.Q20==1],'No':d[d.Q20==2],'Uncertain':d[d.Q20==3],'Regression base':c}; rows=[]
for name,g in groups.items():
 print(name,len(g),g.Q4.nunique(),g.Q3.agg(['count','mean','std']).to_dict())
 for v in controls+['Q10','Q11','Q15','Q4']:
  for code,n in g[v].fillna('Missing').value_counts().items(): rows.append([name,v,code,n,len(g),100*n/len(g)])
r=pd.DataFrame(rows,columns=['sample','variable','category','n','denominator','percent']);r.to_csv(p/'results'/'obs10_profile.csv',index=False); print(r[r.variable!='Q4'].pivot(index=['variable','category'],columns='sample',values='percent').round(1).to_string());print('outcome Ns',[(o,len(c[c[o].isin([1,2,3,4,5])])) for o in cols[-4:]]);print('top countries',countries.head(10)); print('country missing',d.Q4.isna().sum())
