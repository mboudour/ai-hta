import pandas as pd,numpy as np,pygraphviz as pgv
E2,d=pd.read_pickle('work/net.pkl'); lab=d.set_index('pub_id').grp.to_dict()
names={'FOR':'AI-for-HTA','OF':'HTA-of-AI','BOTH':'Intersection'}; order=['FOR','BOTH','OF']
M=pd.DataFrame(0.0,index=order,columns=order)
for a,b,w in E2:
    x,y=lab[a],lab[b]; M.loc[x,y]+=w; M.loc[y,x]+=w
e=M/M.values.sum(); ai=e.sum(axis=1); r=(np.trace(e.values)-(ai**2).sum())/(1-(ai**2).sum())
print('weighted quotient assortativity r =',round(r,3))
n=d.grp.value_counts(); iso=d.groupby('grp').iso.mean()
col={'FOR':'#4C78A8','OF':'#F58518','BOTH':'#8E8E8E'}
pos={'FOR':(100,100),'BOTH':(330,300),'OF':(560,100)}   # points
mx=max(M.loc['FOR','BOTH'],M.loc['FOR','OF'],M.loc['BOTH','OF'])
G=pgv.AGraph(strict=False,directed=False)
G.graph_attr.update(inputscale='72',splines='line',dpi='200',pad='0.3',outputorder='edgesfirst',forcelabels='true')
for g in order:
    size=0.35+1.4*np.sqrt(n[g]/n.max())
    w_in=M.loc[g,g]/M.loc[g].sum()
    x,y=pos[g]
    G.add_node(g,label='',shape='circle',width=size,height=size,fixedsize='true',style='filled',
               fillcolor=col[g],color='white',pos=f'{x},{y}!')
    G.add_node(g+'_lab',shape='plaintext',fontname='Helvetica',fontsize='11',
               label=f'{names[g]}\nn = {n[g]}\nwithin-class weight {w_in:.0%}\nisolated {iso[g]:.0%}',
               pos=f'{x},{y-size*36-40}!')
for a,b in [('FOR','BOTH'),('BOTH','OF'),('FOR','OF')]:
    w=M.loc[a,b]; (xa,ya),(xb,yb)=pos[a],pos[b]
    G.add_edge(a,b,penwidth=str(1+9*w/mx),color='#555555',label=f'{w:.1f}',fontsize='10',fontname='Helvetica')
G.draw('out/fig1_quotient_coupling.png',prog='neato',args='')
open('out/r_quotient.txt','w').write(str(r))
