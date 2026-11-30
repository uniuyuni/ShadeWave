from structure36 import *
from scipy.sparse import coo_matrix,diags
OUT=Path('/mnt/data/color_council_r37');OUT.mkdir(exist_ok=True)
def overlap(a,b):
    return coo_matrix((np.ones(a.size),(a.ravel(),b.ravel())),shape=(int(a.max()+1),int(b.max()+1))).tocsr()
def mean_on(l,m):
    return np.bincount(l.ravel(),weights=m.ravel())/np.bincount(l.ravel())
def analyze(x,sp):
    levels=[]
    for b in (4,8,16):
        l=labels_for(x,b,True);mu,r,c,cv,part,directions=cells(x,l);p=pal(mu);p2=pal(r[c>0]);m=select(x,p,sp);m2=select(x,p2,sp);s=mean_on(l,m);s2=mean_on(l,m2)
        levels.append(dict(b=b,l=l,mu=mu,m=m,m2=m2,s=s,s2=s2,cov=cv,part=part))
    a,b,c=levels;edges=[overlap(a['l'],b['l']),overlap(b['l'],c['l'])]
    # Transfer coarse score onto finer cells using every overlap, not a hard parent.
    def down(O,s):return np.asarray(O@s).ravel()/np.asarray(O.sum(1)).ravel()
    coarse=down(edges[0],down(edges[1],c['s']));mid=down(edges[0],b['s']);fine=a['s'];l=a['l'];stack=np.stack([fine,mid,coarse]);dis=stack.std(0)[l];avg=stack.mean(0)[l]
    # Retain raw pixel residual from fine color decomposition, or guide from original RGB.
    residual=a['m']-fine[l];gate=np.clip(dis/.15,0,1);g=guided_rgb(x,avg,r=4)
    maps={'fine':a['m'],'mid':b['m'],'coarse':c['m'],'mid_two':b['m2'],'mean_transfer':np.mean([t['m'] for t in levels],0),'graph_guided':g,'graph_residual':np.clip(g+residual,0,1),'graph_adaptive':np.clip((1-gate)*g+gate*a['m']+ (1-gate)*residual,0,1),'graph_two':guided_rgb(x,(a['s2']+down(edges[0],b['s2'])+down(edges[0],down(edges[1],c['s2'])))[l]/3,r=4)}
    stats=[]
    for O in edges:
        cnt=np.asarray(O.sum(1)).ravel();mx=O.max(axis=1).toarray().ravel();stats.append({'nodes':list(O.shape),'edges':int(O.nnz),'weighted_dominant_overlap':float(mx.sum()/cnt.sum()),'multi_parent_fraction':float(np.mean(np.diff(O.indptr)>1))})
    return maps,levels,dis,stats

def main():
    rows=[]
    for kind in ['flat','near','texture','ring','pure','fine']:
        for i in range(12,16):
            x,F,a,sp=source(kind,i);m,_,_,stats=analyze(x,sp);native,_=calc(x,sp);m.update(base=native['base'],native=native['region_route']);rows.append(dict(kind=kind,seed=i,mae={k:mae(v,a) for k,v in m.items()},stats=stats));print(kind,i,flush=True)
    summary={k:{n:float(np.mean([r['mae'][n] for r in rows if k=='all' or r['kind']==k])) for n in rows[0]['mae']} for k in ['all','flat','near','texture','ring','pure','fine']};(OUT/'synthetic.json').write_text(json.dumps(dict(rows=rows,summary=summary),indent=2));print(summary,flush=True)
    rr=[]
    for tag,path,s,mode in [('yellow','_DSF9281(1).jpg',(.55,.85),'L+'),('red','IMGP1299.JPG',(.45,.51),'hue'),('glass','_DSF9353(1).JPG',(.42,.69),'L+')]:
        x=load(Path('/mnt/data')/path);h,w=x.shape[:2];sp=(round(s[0]*(h-1)),round(s[1]*(w-1)));m,ls,dis,stats=analyze(x,sp);native,_=calc(x,sp);lo=area2(x);_,lowguard=calc(lo,(sp[0]//2,sp[1]//2));G=guided(x,lo,lowguard);q=lab(x,N);d=edit(x,mode);core=np.s_[sp[0]-6:sp[0]+7,sp[1]-6:sp[1]+7];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];ds={'base':native['base'][...,None]*d,'mid_two':m['mid_two'][...,None]*d,'graph_guided':m['graph_guided'][...,None]*d,'graph_residual':m['graph_residual'][...,None]*d,'graph_guard':old.component(x,m['graph_adaptive'],mode)*G[...,None]};png(x,OUT/f'{tag}_original.png')
        for t in ls:png(t['mu'][t['l']],OUT/f'{tag}_scale{t["b"]}.png')
        Image.fromarray(np.uint8(np.clip(dis/.3,0,1)*255)).save(OUT/f'{tag}_disagreement.png')
        def strength(v,k):return float(old.norm(lab(perceptual_y(x[core]+k*v[core],WEIGHTS['sRGB'],N),N)-q[core]).mean())
        target=strength(ds['base'],1)
        for name,v in ds.items():
            match=strength(v,3)>=target;k=brentq(lambda k:strength(v,k)-target,0,3) if match else 3;out=perceptual_y(x+k*v,WEIGHTS['sRGB'],N);dd=lab(out,N)-q;hf=dd-gf(dd,(2,2,0));rr.append(dict(tag=tag,method=name,matched=bool(match),amount=k,core=strength(v,k),green_dL=float(dd[green][...,0].mean()),hf=rms(hf),stats=stats));png(out,OUT/f'{tag}_{name}.png');print(rr[-1],flush=True)
        (OUT/'real.json').write_text(json.dumps(rr,indent=2))
if __name__=='__main__':main()
