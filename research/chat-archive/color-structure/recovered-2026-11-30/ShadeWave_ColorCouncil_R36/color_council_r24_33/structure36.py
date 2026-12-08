from mosaic35 import *
from skimage.segmentation import find_boundaries
from scipy.ndimage import median_filter
OUT=Path('/mnt/data/color_council_r36');OUT.mkdir(exist_ok=True)
def labels_for(x,b,adaptive):
 h,w=x.shape[:2]
 if adaptive:
  l=slic(lab(x,N),n_segments=max(4,round(h*w/b**2)),compactness=.15,convert2lab=False,start_label=0,enforce_connectivity=True,channel_axis=-1)
 else:
  y,j=np.indices((h,w));l=y//b*((w+b-1)//b)+j//b
 return np.unique(l,return_inverse=True)[1].reshape(h,w)
def cells(x,l):
 flat=x.reshape(-1,3); ids=l.ravel(); order=np.argsort(ids,kind='stable'); groups=np.split(order,np.flatnonzero(np.diff(ids[order]))+1); means=[];reps=[];counts=[];covs=[];part=np.empty_like(ids);directions=[]
 for i,ix in enumerate(groups):
  z=flat[ix];mu=z.mean(0);c=(z-mu).T@(z-mu)/len(z);val,vec=np.linalg.eigh(c);t=(z-mu)@vec[:,-1]; sel=t>np.median(t);means.append(mu);covs.append(c);directions.append(vec[:,-1]);
  if sel.any() and (~sel).any():
   reps.extend([z[~sel].mean(0),z[sel].mean(0)]);counts.extend([int((~sel).sum()),int(sel.sum())]);part[ix]=np.where(sel,2*i+1,2*i)
  else:reps.extend([mu,mu]);counts.extend([len(z),0]);part[ix]=2*i
 return np.array(means),np.array(reps),np.array(counts),np.array(covs),part.reshape(l.shape),np.array(directions)
def pal(z,K=4):
 # Same greedy geometry for mean and two-component samples; no spatial median on unordered rows.
 idx=[int(np.argmax(np.linalg.norm(z-z.mean(0),axis=1)))]
 while len(idx)<K:
  p=z[idx];w=simplex(z[None],p)[0];e=np.linalg.norm(z-w@p,axis=1);j=int(e.argmax())
  if e[j]<.006:break
  idx.append(j)
 return z[idx]
def select(x,p,sp):return simplex(x,p)[...,assign(x,p,[(*sp,1)])].sum(-1)
def evaluate36(x,sp,b=8,adaptive=True):
 l=labels_for(x,b,adaptive);mu,r,c,cv,part,directions=cells(x,l);z=r[c>0];mosaic=mu[l];p0=pal(mu);p1=pal(z);m0=select(x,p0,sp);m1=select(x,p1,sp);cell0=simplex(mu[None],p0)[0][:,assign(x,p0,[(*sp,1)])].sum(-1);rv=simplex(r[None],p1)[0][:,assign(x,p1,[(*sp,1)])].sum(-1);cell1=(rv.reshape(-1,2)*c.reshape(-1,2)).sum(1)/c.reshape(-1,2).sum(1)
 # Restore from coarse cell scores using raw pixel colors; no hard partition boundary in final map.
 out={'mean_transfer':m0,'two_transfer':m1,'mean_guided':guided_rgb(x,cell0[l],r=b),'two_guided':guided_rgb(x,cell1[l],r=b),'two_part_guided':guided_rgb(x,rv[part],r=max(2,b//2))}
 # Measure how much information is lost by mean vs two representatives, and preserve exact spot color in palette assignment.
 err0=np.mean((x-mosaic)**2);err1=np.mean((x-r[part])**2)
 return out,dict(labels=l,mean=mosaic,components=r[part],cov=cv,p0=p0,p1=p1,err0=float(err0),err1=float(err1),cells=len(mu),part=part)
def main():
 rows=[]
 for kind in ['flat','near','texture','ring','pure','fine']:
  for i in range(8,12):
   x,F,a,sp=source(kind,i);out={};info={}
   for adaptive in [False,True]:
    tag='slic' if adaptive else 'grid';m,s=evaluate36(x,sp,adaptive=adaptive);out.update({tag+'_'+k:v for k,v in m.items()});info[tag]=dict(err0=s['err0'],err1=s['err1'],cells=s['cells'])
   native,_=calc(x,sp);out.update(base=native['base'],native=native['region_route']);r=dict(kind=kind,seed=i,mae={k:mae(v,a) for k,v in out.items()},rgb={k:rms(v[...,None]*edit(x,'L+')-a[...,None]*edit(F,'L+')) for k,v in out.items()},info=info);rows.append(r);log(kind,i,r['mae'])
  (OUT/'results.json').write_text(json.dumps(rows,indent=2))
 for k in sorted(set(r['kind'] for r in rows))+['all']:
  rr=[r for r in rows if k=='all' or r['kind']==k];log(k,{n:round(float(np.mean([r['mae'][n] for r in rr])),6) for n in rr[0]['mae']})
if __name__=='__main__':main()
