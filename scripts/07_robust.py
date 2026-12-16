import pandas as pd,numpy as np,re,collections,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(7)
E2,d=pd.read_pickle('work/net.pkl'); lab=d.set_index('pub_id').grp.to_dict()
d['jr']=d.journal.fillna('NA').str.lower().str.strip()
d['yb']=pd.cut(d.year,[1999,2019,2022,2024,2026],labels=False)
sub=[(a,b,w) for a,b,w in E2 if lab[a]!='BOTH' and lab[b]!='BOTH']
nodes=sorted({x for a,b,w in sub for x in (a,b)}); ix={n:i for i,n in enumerate(nodes)}
A=np.array([ix[a] for a,b,w in sub]); B=np.array([ix[b] for a,b,w in sub]); W=np.array([w for a,b,w in sub])
dd=d.set_index('pub_id').loc[nodes]
L=(dd.grp=='FOR').values
def cross(L): return W[L[A]!=L[B]].sum()/W.sum()
obs=cross(L)
def strat_perm(keys,n=5000):
    groups=pd.Series(range(len(nodes))).groupby(keys.values).apply(list)
    out=[]
    for _ in range(n):
        Lp=L.copy()
        for g in groups:
            if len(g)>1: Lp[g]=rng.permutation(L[g])
        out.append(cross(Lp))
    return np.array(out)
res={}
for name,keys in [('random',pd.Series(0,index=dd.index)),('year band',dd.yb),('journal',dd.jr),('journal x year band',dd.jr+'_'+dd.yb.astype(str))]:
    nl=strat_perm(keys); mix=(pd.Series(L).groupby(keys.values).transform(lambda s:0<s.mean()<1)).mean()
    res[name]=(nl.mean(),np.quantile(nl,.025),np.quantile(nl,.975),(np.sum(nl<=obs)+1)/(len(nl)+1),mix)
    print(f'{name:22s} null={nl.mean():.3f} [{np.quantile(nl,.025):.3f},{np.quantile(nl,.975):.3f}] p={res[name][3]:.4f}  share of nodes in mixed strata={mix:.2f}')
print('observed cross share',round(obs,3))
# topical benchmark: within HTA-of-AI, split by NMF-3 theme (cost-effectiveness vs governance): cross share for that split
th=pd.read_pickle('work/tests_d.pkl').set_index('pub_id').loc[nodes].nmf3
for t1,t2,nm in [(1,0,'HTA-of-AI: cost-effectiveness vs governance')]:
    m=(dd.grp=='OF').values&th.isin([t1,t2]).values
    keep=m[A]&m[B]; Lt=(th.values==t1)
    cs=W[keep&(Lt[A]!=Lt[B])].sum()/W[keep].sum()
    nl=[]; idx=np.where(m)[0]
    for _ in range(3000):
        Lq=Lt.copy(); Lq[idx]=rng.permutation(Lt[idx]); nl.append(W[keep&(Lq[A]!=Lq[B])].sum()/W[keep].sum())
    print(f'benchmark {nm}: cross share={cs:.3f} null={np.mean(nl):.3f}; ratio obs/null={cs/np.mean(nl):.2f} vs FOR/OF ratio={obs/res["random"][0]:.2f}')
    res['bench']=(cs,np.mean(nl))
pd.to_pickle(res,'work/robust_null.pkl')
