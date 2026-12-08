import pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parents[1]
outcomes=['Q23a','Q23b','Q23c','Q23d']
d=pd.read_excel(p/'data'/'final dataset.xlsx',usecols=['Q4','Q20']+outcomes)
d=d[d.Q20.isin([1,2,3])]; counts=d.Q4.value_counts(); d=d[d.Q4.isin(counts[counts>=30].index)]
rows=[]
for o in outcomes:
 for c,g in d.groupby('Q4'):
  a=g.loc[(g.Q20==1)&g[o].isin(range(1,6)),o]; b=g.loc[(g.Q20==3)&g[o].isin(range(1,6)),o]
  if min(len(a),len(b))<20: continue
  delta=int(a.sum())*len(b)-int(b.sum())*len(a)
  rows.append(dict(outcome=o,country=c,n_yes=len(a),n_uncertain=len(b),mean_yes=a.mean(),mean_uncertain=b.mean(),difference=a.mean()-b.mean(),direction='Higher' if delta>0 else 'Lower' if delta<0 else 'Equal'))
r=pd.DataFrame(rows);r.to_csv(p/'results'/'obs18_country_comparisons.csv',index=False)
s=pd.crosstab(r.outcome,r.direction).reindex(columns=['Higher','Lower','Equal'],fill_value=0);s['Total']=s.sum(axis=1); print(s);print('unique',r.country.nunique(),'intersection',len(set.intersection(*(set(g.country) for _,g in r.groupby('outcome'))))); print(r[r.direction=='Equal']);print('country differences',[(o,sorted(set(r.country)-set(g.country))) for o,g in r.groupby('outcome')]);s.to_csv(p/'results'/'obs18_summary.csv')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,3.6)); labels=['Consult lecturers','Disclose ChatGPT use','Report unethical practices','Protect personal information']; left=[0]*4
for k,color in [('Higher','#347a83'),('Lower','#b6b6b6'),('Equal','#e5e5e5')]:
 vals=100*s[k]/s.Total; ax.barh(labels,vals,left=left,label=k,color=color,height=.55)
 for i,(v,n,l) in enumerate(zip(vals,s[k],left)):
  if v>=7: ax.text(l+v/2,i,f'{n} ({v:.0f}%)',ha='center',va='center',color='white' if k=='Higher' else '#222',fontsize=10)
 left=[a+b for a,b in zip(left,vals)]
ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Percentage of eligible countries');ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False);ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0);fig.tight_layout();fig.savefig(p/'results'/'Figure_2_verified.png',dpi=600,bbox_inches='tight');fig.savefig(p/'results'/'Figure_2_verified.svg',bbox_inches='tight')
