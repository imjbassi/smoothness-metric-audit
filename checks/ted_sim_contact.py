"""Own replay: set saved sim state, ask MuJoCo which geoms touch; score TED with that partition."""
import sys,os,re,h5py,numpy as np,csv
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import ted_independent as M, mujoco
from multiprocessing import Pool
SRC,OBJ,OUT=sys.argv[1:4]
import importlib.util
RS=os.path.dirname(importlib.util.find_spec('robosuite').origin)
def mk():
    with h5py.File(SRC,'r') as f: k=next(iter(f['data'])); x=f['data'][k].attrs['model_file']
    x=re.sub(r'(file=")[^"]*?/robosuite/(models/)',lambda m:m[1]+RS+'/'+m[2],x)
    import xml.etree.ElementTree as ET
    t=ET.fromstring(x); bad=set(); par={c:q for q in t.iter() for c in q}
    for e in list(t.iter()):
        f_=e.get('file')
        if f_ and not os.path.exists(f_): bad.add(e.get('name')); par[e].remove(e)
    drop=[]
    for e in list(t.iter()):
        if e.tag=='geom' and e.get('mesh') in bad: drop.append(e.get('name')); par[e].remove(e)
        elif e.tag=='material' and e.get('texture') in bad: del e.attrib['texture']
    global DROP; DROP=drop
    return mujoco.MjModel.from_xml_string(ET.tostring(t,encoding='unicode'))
def runs(c):
    b=[0]+[i for i in range(1,len(c)) if c[i]!=c[i-1]]+[len(c)]; return list(zip(b[:-1],b[1:]))
def work(keys):
    m=mk(); d=mujoco.MjData(m); N=lambda t,i:mujoco.mj_id2name(m,t,i) or ''
    G=[N(mujoco.mjtObj.mjOBJ_GEOM,i) for i in range(m.ngeom)]; B=[N(mujoco.mjtObj.mjOBJ_BODY,m.geom_bodyid[i]) for i in range(m.ngeom)]
    side=np.array([1 if re.search('finger1|leftfinger',g+b) and 'gripper' in g+b else 2 if re.search('finger2|rightfinger',g+b) and 'gripper' in g+b else 0 for g,b in zip(G,B)])
    pad=np.array(['pad' in g for g in G]); obj=np.array([OBJ.lower() in b.lower() for b in B])
    assert obj.any() and (side==1).any() and (side==2).any() and pad.any()
    R=[]
    with h5py.File(SRC,'r') as f:
        for k in keys:
            g=f['data'][k]; st=g['states'][:]; o=g['obs']; P=o['robot0_eef_pos'][:].astype(float); Q=o['robot0_eef_quat'][:].astype(float)
            F=np.zeros((len(st),4),bool)
            for t,s in enumerate(st):
                d.qpos[:]=s[1:1+m.nq]; d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]; mujoco.mj_forward(m,d) if t==0 else (mujoco.mj_kinematics(m,d),mujoco.mj_comPos(m,d),mujoco.mj_collision(m,d))
                for c in range(d.ncon):
                    a,b=d.contact.geom1[c],d.contact.geom2[c]
                    if obj[a]: a,b=b,a
                    if obj[b] and side[a]: F[t,side[a]-1]=1; F[t,side[a]+1]|=pad[a]
            r=dict(demo=k,i=int(k.split('_')[1]),succ=float(g['rewards'][-1]>0))
            for n,c in (('any',F[:,0]|F[:,1]),('both',F[:,0]&F[:,1]),('pads',F[:,2]&F[:,3])):
                sg=runs(c); r['ted_'+n]=M.score(P,Q,sg,exact=True); r['alg1_'+n]=M.score(P,Q,sg,alg=True,exact=True); r['nseg_'+n]=len(sg); r['fr_'+n]=c.mean()
            R.append(r)
    return R
if __name__=='__main__':
    m_=mk(); print('dropped geoms',DROP,'nq',m_.nq,'nv',m_.nv)
    with h5py.File(SRC,'r') as f: K=list(f['data'])
    with Pool(int(sys.argv[4])) as p: R=[r for x in p.imap(work,[K[i::24] for i in range(24)]) for r in x]
    with open(OUT,'w',newline='') as h: w=csv.DictWriter(h,R[0]); w.writeheader(); w.writerows(R)
    y=np.array([r['succ']>0 for r in R]); i=np.array([r['i'] for r in R]); ck=np.argsort(np.argsort(i))//300
    def auc(p,s):
        a,b=np.sort(s[p]),s[~p]; l,h=np.searchsorted(a,b,'left'),np.searchsorted(a,b,'right'); return (l+.5*(h-l)).sum()/(len(a)*len(b))
    rng=np.random.default_rng(3)
    for c in [c for c in R[0] if c[:3] in('ted','alg','nse','fr_')]:
        s=np.array([r[c] for r in R],float); bs=[]
        if c[:3] in ('nse','fr_'): s=-s
        for _ in range(1000):
            j=np.concatenate([np.where(ck==q)[0] for q in rng.integers(0,ck.max()+1,ck.max()+1)])
            if 0<y[j].sum()<len(j): bs.append(auc(y[j],s[j]))
        w=[(auc(y[ck==q],s[ck==q]),y[ck==q].sum()*(~y[ck==q]).sum()) for q in range(ck.max()+1) if min(y[ck==q].sum(),(~y[ck==q]).sum())>=20]
        print(c,'%.3f clust [%.3f %.3f] within %.3f kept %d'%(auc(y,s),*np.percentile(bs,[2.5,97.5]),np.average([a for a,_ in w],weights=[b for _,b in w]),y[np.argsort(s,kind='stable')[:len(s)//2]].sum()))
    for n in ('any','both','pads'):
        g=np.array([r['nseg_'+n] for r in R]); q=g>1; print(n,'rollouts with contact',q.sum(),'succ',y[q].sum(),'TED among those %.3f'%auc(y[q],np.array([r['ted_'+n] for r in R])[q]))
