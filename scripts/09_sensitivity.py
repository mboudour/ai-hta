import pandas as pd,numpy as np,collections,itertools,warnings; warnings.filterwarnings('ignore')
import statsmodels.formula.api as smf
rng=np.random.default_rng(3)
u=pd.read_pickle('work/union.pkl'); _,_,_,un=pd.read_pickle('work/validate.pkl'); pr=pd.read_pickle('work/refs.pkl')
g=u.set_index('pub_id').group.replace({'AI-for-HTA':'FOR','HTA-of-AI':'OF','both':'BOTH'})
pred=un.set_index('pub_id').pred.map({'AI-for-HTA':'FOR','HTA-of-AI':'OF'}).dropna()
g.loc[pred.index]=pred
g=g[g.isin(['FOR','OF','BOTH'])]
R=pr[pr.pub_id.isin(g.index)].groupby('pub_id').ref_id.apply(set).to_dict()
inv=collections.defaultdict(list)
for p,rs in R.items():
    for r in rs: inv[r].append(p)
cnt=collections.Counter()
for r,ps in inv.items():
    for a,b in itertools.combinations(sorted(ps),2): cnt[(a,b)]+=1
E=[(a,b,c/np.sqrt(len(R[a])*len(R[b]))) for (a,b),c in cnt.items() if c>=2 and g[a]!='BOTH' and g[b]!='BOTH']
nodes=sorted({x for a,b,w in E for x in (a,b)}); ix={n:i for i,n in enumerate(nodes)}
A=np.array([ix[a] for a,b,w in E]); B=np.array([ix[b] for a,b,w in E]); W=np.array([w for a,b,w in E])
L=np.array([g[n]=='FOR' for n in nodes]); cs=lambda L:W[L[A]!=L[B]].sum()/W.sum()
obs=cs(L); null=[cs(rng.permutation(L)) for _ in range(3000)]
print(f'with classifier-assigned papers: n={len(g)} ({g.value_counts().to_dict()}), connected {len(nodes)}; cross share {obs:.3f} vs null {np.mean(null):.3f}, p={(np.sum(np.array(null)<=obs)+1)/3001:.4f}')
pd.to_pickle((len(g),g.value_counts().to_dict(),obs,np.mean(null)),'work/sens.pkl')
