from ensemble import *
def generate(seed,n,shape):
 r=np.random.default_rng(seed);Y,X=np.mgrid[-16:17,-16:17];data=[];ys=[]
 for i in range(n):
  A=r.uniform(.08,.65,3);B=r.uniform(.08,.65,3);th=r.uniform(0,6.28);u=X*np.cos(th)+Y*np.sin(th);v=-X*np.sin(th)+Y*np.cos(th);s=r.uniform(1.3,4.5);rad=r.uniform(8,14)
  if shape=='arc':d=u+r.uniform(-.06,.06)*v*v
  else:d=np.hypot(X-rad*np.cos(th),Y-rad*np.sin(th))-rad
  a=ndtr(d/s);b=.5+.5*np.tanh(d/(s*1.6));tex=1+r.uniform(0,.14)*np.sin(X*r.uniform(.2,1)+Y*r.uniform(.2,1)+r.uniform(0,6));noise=r.normal(0,.002,(33,33,3));m=(A+(B-A)*a[...,None])*tex[...,None]+noise;p=(A+(B-A)*b[...,None])*tex[...,None]+noise
  data.extend([m,p]);ys.extend([1,0])
 return np.array(data),np.array(ys)
def main():
 # matched-texture curved profile challenge, different train/calibration/test geometry, no tuning on test
 x,y=dataset(2020,80);v,z=dataset(3020,60);a,b=generate(6020,80,'arc');c,d=generate(7020,60,'arc');old,oy=dataset(4020,80);hold,hy=generate(8020,100,'ring');X,V,A,C,O,H=map(extract,[x,v,a,c,old,hold]);out={}
 for label,train,ty,val,vy in [('original',X,y,V,z),('augmented',np.r_[X,A],np.r_[y,b],np.r_[V,C],np.r_[z,d])]:
  ms=[model().fit(train[:,q],ty) for q in cols];p=np.stack([m.predict_proba(val[:,q])[:,1] for m,q in zip(ms,cols)],-1);st=model().fit(p,vy);ad=model().fit(meta(p,val),vy);am=model().fit(train,ty)
  out[label]={n:{k:score(v,t) for k,v in probs(f,ms,st,ad,am).items()} for n,f,t in [('old',O,oy),('matched_ring',H,hy)]}
 print(json.dumps(out,indent=2));(P/'challenge.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
