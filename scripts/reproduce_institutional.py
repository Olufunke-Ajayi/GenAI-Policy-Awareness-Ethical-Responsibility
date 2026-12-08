import pandas as pd, numpy as np, unicodedata, re, sys
from pathlib import Path
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
root=Path(__file__).resolve().parents[1]
D=pd.read_excel(root/'data'/'final dataset.xlsx'); D=D[D.Q20.isin([1,2,3])].copy(); D=D[D.Q4.isin(D.Q4.value_counts().loc[lambda x:x>=30].index)].copy()
def normalize(x):
    if pd.isna(x): return None
    s=' '.join(unicodedata.normalize('NFKC',str(x)).casefold().split())
    return s if any(c.isalpha() for c in s) else None
D['name']=D.Q5.map(normalize); D=D.dropna(subset=['name']); D['inst']=D.Q4.astype(str)+'::'+D.name
print('retained',len(D),'groups',D.inst.nunique(),flush=True)
controls=['Q2','Q6','Q7','Q8','Q9','Q14']; rows=[]
for threshold in [5,10,20]:
    g=D.groupby('inst').Q20.agg(['size','nunique']); v=D[D.inst.isin(g.index[(g['size']>=threshold)&(g['nunique']>=2)])].copy(); print(threshold,len(v),v.inst.nunique(),flush=True)
    for o in ['Q23a','Q23b','Q23c','Q23d']:
        t=v[v[o].isin([1,2,3,4,5])].dropna(subset=controls).copy(); t['policy']=t.Q20.map({1:'yes',2:'no',3:'unknown'})
        for fe in ['Q4','inst']:
            m=smf.ols(o+' ~ C(policy, Treatment(reference="unknown")) + '+' + '.join('C('+c+')' for c in controls)+' + C('+fe+')',data=t).fit(cov_type='cluster',cov_kwds={'groups':t.Q4})
            names=list(m.params.index); a=next(i for i,k in enumerate(names) if 'policy' in k and '[T.yes]' in k); b=next(i for i,k in enumerate(names) if 'policy' in k and '[T.no]' in k)
            for label,terms in [('yes_unknown',[(a,1)]),('no_unknown',[(b,1)]),('yes_no',[(a,1),(b,-1)])]:
                r=np.zeros(len(names));
                for i,w in terms:r[i]=w
                z=m.t_test(r); lo,hi=z.conf_int()[0]; rows.append(dict(threshold=threshold,outcome=o,fe=fe,n=len(t),countries=t.Q4.nunique(),groups=t.inst.nunique(),contrast=label,b=float(z.effect[0]),lo=lo,hi=hi,p=float(z.pvalue)))
R=pd.DataFrame(rows); R['holm12']=R.groupby(['threshold','fe']).p.transform(lambda x:multipletests(x,method='holm')[1]); R.to_csv(root/'results'/'institutional_reproduced.csv',index=False)
old=pd.read_csv(root/'results'/'institutional_sensitivity_verified.csv'); M=R.merge(old,on=['threshold','outcome','fe','contrast'],suffixes=('_new','_old')); print('max differences', {c:float((M[c+'_new']-M[c+'_old']).abs().max()) for c in ['n','groups','b','lo','hi','p','holm12']})
