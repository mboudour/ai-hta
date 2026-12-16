import pandas as pd,numpy as np,warnings; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf, statsmodels.api as sm
d=pd.read_pickle('work/tests_d.pkl')
X='C(grp, Treatment("OF")) + yc + I(yc**2) + review + conf + lref + lauth'
out=[]
def rep(name,m,exp=True):
    for t in ['C(grp, Treatment("OF"))[T.FOR]','C(grp, Treatment("OF"))[T.BOTH]']:
        b,ci,p=m.params[t],m.conf_int().loc[t],m.pvalues[t]
        f=np.exp if exp else (lambda x:x)
        out.append((name,t.split('T.')[1][:-1],f(b),f(ci[0]),f(ci[1]),p))
rep('Funded (logit OR)',smf.logit('funded ~ '+X,d).fit(disp=0,cov_type='HC1'))
rep('Citations (Poisson QML RR)',smf.glm('times_cited ~ '+X,d,family=sm.families.Poisson(),offset=np.log(d.expo)).fit(cov_type='HC1'))
nb=smf.glm('times_cited ~ '+X,d,family=sm.families.NegativeBinomial(alpha=1.0),offset=np.log(d.expo)).fit(cov_type='HC1'); rep('Citations (NB a=1 RR)',nb)
d['lfcr']=np.log1p(d.fcr)
rep('log(1+FCR) (OLS, ×)',smf.ols('lfcr ~ '+X,d.dropna(subset=['lfcr'])).fit(cov_type='HC1'))
rep('Grants (Poisson QML RR)',smf.glm('ngr ~ '+X,d,family=sm.families.Poisson()).fit(cov_type='HC1'))
rep('Policy-cited (logit OR)',smf.logit('policy ~ '+X,d).fit(disp=0,cov_type='HC1'))
o=pd.DataFrame(out,columns=['outcome','group','ratio','lo','hi','p']); print(o.round(3).to_string()); o.to_csv('out/results_regressions.csv',index=False)
print('FCR available',d.fcr.notna().sum())
