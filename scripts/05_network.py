import pandas as pd,numpy as np,collections,itertools,warnings; warnings.filterwarnings('ignore')
rng=np.random.default_rng(0)
d=pd.read_pickle('work/tests_d.pkl'); pr=pd.read_pickle('work/refs.pkl')
pr=pr[pr.pub_id.isin(d.pub_id)]
R=pr.groupby('pub_id').ref_id.apply(set).to_dict()
ids=d.pub_id.tolist(); lab=d.set_index('pub_id').grp.to_dict()
# --- bibliographic coupling (>=2 shared refs, Salton)
inv=collections.defaultdict(list)
for p,rs in R.items():
    for r in rs: inv[r].append(p)
cnt=collections.Counter()
for r,ps in inv.items():
    if len(ps)>1:
        for a,b in itertools.combinations(sorted(ps),2): cnt[(a,b)]+=1
E2=[(a,b,c/np.sqrt(len(R[a])*len(R[b]))) for (a,b),c in cnt.items() if c>=2]
print('pubs with refs',len(R),'edges',len(E2))
deg=collections.Counter(); 
for a,b,w in E2: deg[a]+=1; deg[b]+=1
d['iso']=(~d.pub_id.isin(deg)).astype(int)
print('isolation share by group\n',d.groupby('grp').iso.mean().round(3))
# --- mixing: share of coupling weight between FOR and OF (excluding BOTH), vs label permutation null
sub=[(a,b,w) for a,b,w in E2 if lab[a]!='BOTH' and lab[b]!='BOTH']
nodes=sorted({x for a,b,w in sub for x in (a,b)}); idx={n:i for i,n in enumerate(nodes)}
A=np.array([idx[a] for a,b,w in sub]); B=np.array([idx[b] for a,b,w in sub]); W=np.array([w for a,b,w in sub])
L=np.array([lab[n]=='FOR' for n in nodes])
def stats(L):
    cross=(L[A]!=L[B]); return W[cross].sum()/W.sum(), cross.mean()
obs=stats(L); null=np.array([stats(rng.permutation(L)) for _ in range(5000)])
print(f'connected FOR/OF nodes {len(nodes)} (FOR {L.sum()}), edges {len(sub)}')
print(f'cross-group weight share obs={obs[0]:.3f} null mean={null[:,0].mean():.3f} [{np.quantile(null[:,0],.025):.3f},{np.quantile(null[:,0],.975):.3f}] p={(np.sum(null[:,0]<=obs[0])+1)/5001:.4f}')
print(f'cross-group edge share obs={obs[1]:.3f} null mean={null[:,1].mean():.3f} p={(np.sum(null[:,1]<=obs[1])+1)/5001:.4f}')
# weighted attribute assortativity
import networkx as nx
G=nx.Graph(); G.add_weighted_edges_from(sub)
nx.set_node_attributes(G,{n:lab[n] for n in G},'g')
r_obs=nx.attribute_assortativity_coefficient(G,'g'); print('assortativity r (unweighted)',round(r_obs,3))
# --- direct citations within corpus
dc=pr[pr.ref_id.isin(set(ids))]; dc=dc.assign(src=dc.pub_id.map(lab),dst=dc.ref_id.map(lab))
print('within-corpus citations',len(dc)); print(pd.crosstab(dc.src,dc.dst))
pd.to_pickle((E2,d),'work/net.pkl')
