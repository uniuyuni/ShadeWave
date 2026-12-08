"""Known-mixture stress test for acm_auto_endpoint_test.py."""
from acm_auto_endpoint_test import *
from scipy.special import ndtr

def synthetic():
    rng=np.random.default_rng(99);h,w=128,192;y,t=np.mgrid[:h,:w];F=lin(np.array([.72,.64,.18]));D=endpoint_edit(F,.075);a=ndtr((t-96-12*np.sin(y/19))/10);M=np.ones((h,w),np.float32);rows=[]
    for name,b0 in [('blue',[.27,.45,.74]),('green',[.30,.48,.22]),('ochre',[.70,.58,.25]),('near',[.71,.63,.19]),('same',[.72,.64,.18])]:
        B=lin(np.array(b0))+.015*np.sin(t[...,None]*.8+y[...,None]*.7+np.arange(3));I=a[...,None]*F+(1-a[...,None])*B;x=np.clip(I+rng.normal(0,.001,I.shape),0,1).astype(np.float32)
        f,b,p,g,info=auto_anchors(x,M,192/1024);dd=endpoint_edit(f,.075)
        for mode,prior in [('category',np.clip(yellow_score(x)/float(yellow_score(f)),0,1)),('auto',p),('guard',g)]:
            z,_,_=apply(x,M,f,dd,prior,length=3*192/1024,iterations=500);err=z-x-a[...,None]*D;rows.append(dict(bg=name,mode=mode,rmse=float(np.sqrt(np.mean(err**2))),alpha_mae=float(np.mean(abs(prior-a))),anchor_distance=info['anchor_distance']))
    return rows
if __name__=='__main__':print(json.dumps(synthetic(),indent=2))
