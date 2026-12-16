import pandas as pd,numpy as np,re,itertools,collections,warnings; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf, statsmodels.api as sm
rng=np.random.default_rng(0)
u=pd.read_pickle('work/union.pkl')
d=u[u.group.isin(['AI-for-HTA','HTA-of-AI','both'])].copy()
pg=pd.concat([pd.read_csv('data/pub_grants.csv'),pd.read_csv('data_c/pub_grants.csv')]).drop_duplicates()
pp=pd.concat([pd.read_csv('data/pub_policy.csv'),pd.read_csv('data_c/pub_policy.csv')]).drop_duplicates()
pr=pd.concat([pd.read_csv('data/pub_refs.csv'),pd.read_csv('data_c/pub_refs.csv')]).drop_duplicates()
d['funded']=d.pub_id.isin(pg.pub_id).astype(int)
d['ngr']=d.pub_id.map(pg.groupby('pub_id').size()).fillna(0)
d['policy']=d.pub_id.isin(pp.pub_id).astype(int)
d['FOR']=(d.group!='HTA-of-AI').astype(int); d['OF']=(d.group!='AI-for-HTA').astype(int)
d['grp']=d.group.map({'AI-for-HTA':'FOR','HTA-of-AI':'OF','both':'BOTH'})
d['review']=(d.document_type=='REVIEW_ARTICLE').astype(int); d['conf']=(d.document_type=='CONFERENCE_ABSTRACT').astype(int)
d['yc']=d.year-2022; d['lref']=np.log1p(d.n_refs.fillna(0)); d['lauth']=np.log1p(d.authors_count.fillna(1))
d['expo']=np.maximum(2026.9-d.year,0.5)
print('N',len(d),d.grp.value_counts().to_dict())
print(d.groupby('grp')[['funded','policy']].mean().round(3), d.groupby('grp').times_cited.median())
X='C(grp, Treatment("OF")) + yc + I(yc**2) + review + conf + lref + lauth'
res={}
m=smf.logit('funded ~ '+X,d).fit(disp=0,cov_type='HC1'); res['funded (OR)']=m
m2=smf.negativebinomial('times_cited ~ '+X,d,offset=np.log(d.expo)).fit(disp=0,maxiter=200); res['citations (RR)']=m2
m3=smf.negativebinomial('ngr ~ '+X,d).fit(disp=0,maxiter=200); res['grants (RR)']=m3
for k,m in res.items():
    for t in ['C(grp, Treatment("OF"))[T.FOR]','C(grp, Treatment("OF"))[T.BOTH]']:
        ci=np.exp(m.conf_int().loc[t]); print(f'{k:16s} {t[-5:-1]:5s} {np.exp(m.params[t]):.2f} [{ci[0]:.2f},{ci[1]:.2f}] p={m.pvalues[t]:.4f}')
d.to_pickle('work/tests_d.pkl'); pr.to_pickle('work/refs.pkl')
