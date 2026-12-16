import pandas as pd,numpy as np,collections,warnings,re; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import NMF
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
rng=np.random.default_rng(1)
E2,d=pd.read_pickle('work/net.pkl'); lab=d.set_index('pub_id').grp.to_dict()
X='C(grp, Treatment("OF")) + yc + I(yc**2) + review + conf + lref + lauth'
m=smf.logit('iso ~ '+X,d).fit(disp=0,cov_type='HC1')
for t in ['FOR','BOTH']:
    k=f'C(grp, Treatment("OF"))[T.{t}]'; ci=np.exp(m.conf_int().loc[k]); print(f'isolation OR {t}: {np.exp(m.params[k]):.2f} [{ci[0]:.2f},{ci[1]:.2f}] p={m.pvalues[k]:.4f}')
# bridging: for each connected node, share of coupling weight to FOR among FOR+OF neighbours; bridging = 1-|2s-1|
wF=collections.Counter(); wO=collections.Counter()
for a,b,w in E2:
    for x,y in ((a,b),(b,a)):
        if lab[y]=='FOR': wF[x]+=w
        elif lab[y]=='OF': wO[x]+=w
nodes=sorted(n for n in set(wF)|set(wO) if wF[n]+wO[n]>0)
s=pd.Series({n:wF[n]/(wF[n]+wO[n]) for n in nodes}); br=1-np.abs(2*s-1)
g=pd.Series({n:lab[n] for n in nodes})
print('bridging (0=one side only,1=balanced) mean by group\n',br.groupby(g).mean().round(3), g.value_counts().to_dict())
obs=br[g=='BOTH'].mean()-br[g!='BOTH'].mean()
gv=g.values; null=[]
for _ in range(5000):
    p=rng.permutation(gv); null.append(br.values[p=='BOTH'].mean()-br.values[p!='BOTH'].mean())
print(f'BOTH bridging diff={obs:.3f} perm p={(np.sum(np.array(null)>=obs)+1)/5001:.4f}')
# NMF on FOR+OF+BOTH texts: does K=2 recover FOR vs OF?
txt=d.txt.str.replace(r'\b[A-Z]{1,4}\d+[-\d]*\b',' ',regex=True)
stop=list(ENGLISH_STOP_WORDS)+'health technology technologies assessment assessments hta htas artificial intelligence ai study studies results methods conclusions conclusion objective objectives background introduction aim aims used use using based approach paper data sec'.split()
v=TfidfVectorizer(stop_words=stop,min_df=5,max_df=.5,ngram_range=(1,2),sublinear_tf=True,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z-]+\b')
Xm=v.fit_transform(txt); t=np.array(v.get_feature_names_out())
y=(d.grp=='FOR').astype(int).values; m2=(d.grp!='BOTH').values
for K in [2,3,4]:
    nm=NMF(K,init='nndsvda',random_state=0,max_iter=1000); W=nm.fit_transform(Xm); l=W.argmax(1)
    st=[]; 
    for i in range(20):
        idx=rng.choice(Xm.shape[0],int(.8*Xm.shape[0]),replace=False)
        st.append(ari(l,NMF(K,init='random',random_state=i+1,max_iter=1000).fit(Xm[idx]).transform(Xm).argmax(1)))
    a=ari(y[m2],l[m2]); n=nmi(y[m2],l[m2])
    nullA=[ari(rng.permutation(y[m2]),l[m2]) for _ in range(2000)]
    print(f'K={K} stability={np.mean(st):.2f} ARI(vs FOR/OF)={a:.3f} NMI={n:.3f} perm p={(np.sum(np.array(nullA)>=a)+1)/2001:.4f}')
    print(pd.crosstab(d.grp.values,l))
    for c in range(K): print('   ',c,', '.join(t[np.argsort(-nm.components_[c])[:12]]))
    d[f'nmf{K}']=l
d.to_pickle('work/tests_d.pkl')
