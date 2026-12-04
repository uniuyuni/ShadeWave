import numpy as np
def synth(case,rng):
    # target mean L,C,h; broad/narrow target; competing color with close h or L/C.
    configs=[([.65,.13,85],[.07,.016,5],[.65,.13,111],[.07,.016,5]),([.58,.14,85],[.035,.018,5],[.78,.14,85],[.035,.018,5]),([.65,.17,85],[.045,.012,5],[.65,.07,85],[.045,.012,5]),([.65,.13,85],[.13,.027,9],[.65,.10,130],[.08,.02,8]),([.65,.13,85],[.06,.02,7],[.65,.13,96],[.06,.02,7]),([.65,.13,358],[.07,.016,5],[.65,.13,24],[.07,.016,5])]
    a,sa,b,sb=configs[case]; q=np.empty((100,160,3));q[:,:80]=rng.normal(a,sa,(100,80,3));q[:,80:]=rng.normal(b,sb,(100,80,3));q[...,0]=np.clip(q[...,0],.01,.99);q[...,1]=np.maximum(q[...,1],.008);q[...,2]%=360
    # deliberately representative center spot, but local variance still from real sampled neighborhood
    q[50,40]=a;return q

def met(m,t):
    return dict(target=float(m[t].mean()),leak=float(m[~t].mean()),soft_iou=float(m[t].sum()/(t.sum()+m[~t].sum())),mae=float(np.abs(m-t).mean()))
