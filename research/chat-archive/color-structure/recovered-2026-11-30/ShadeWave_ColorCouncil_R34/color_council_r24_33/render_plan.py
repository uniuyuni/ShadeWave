from scale_cache import *
from PIL import ImageCms
import io
from dataclasses import dataclass

@dataclass(frozen=True)
class Plan:
    source: np.ndarray
    mask: np.ndarray
    key: str
    def displacement(self,mode,component=False):
        return old.component(self.source,self.mask,mode) if component else self.mask[...,None]*edit(self.source,mode)
    def render(self,mode,amount=1,component=False):
        if amount==0:return self.source.copy()
        return self.source+amount*self.displacement(mode,component)
    def preview(self,mode,amount=1,component=False):
        return area2(self.render(mode,amount,component))
    def tiled(self,mode,amount=1,component=False,tile=31):
        # Spatial displacement must be evaluated on the full source, not on independent tiles.
        if amount==0:return self.source.copy()
        d=self.displacement(mode,component);out=np.empty_like(self.source)
        for y in range(0,out.shape[0],tile):
            for x in range(0,out.shape[1],tile):
                s=np.s_[y:y+tile,x:x+tile];out[s]=self.source[s]+amount*d[s]
        return out
MODEL=hashlib.sha256((P/'models.joblib').read_bytes()).hexdigest()
def make_plan(x,mask,spot,method):
    a=np.array(x,copy=True,order='C');b=np.array(mask,copy=True,order='C');key=hashlib.sha256(repr((a.shape,a.dtype.str,b.dtype.str,spot,method,MODEL,'linear-sRGB','R34-v1')).encode()+a.tobytes()+b.tobytes()).hexdigest();a.flags.writeable=False;b.flags.writeable=False;return Plan(a,b,key)

def load(path):
    im=Image.open(path);profile=im.info.get('icc_profile');assert profile,'missing ICC';im=ImageCms.profileToProfile(im,ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile('sRGB'),outputMode='RGB');s=np.asarray(im,dtype=float)/255;x=np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4);return resize(x,(214,320,3),anti_aliasing=True,preserve_range=True)
def png(x,path):
    s=np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055);Image.fromarray(np.uint8(np.round(np.clip(s,0,1)*255))).save(path)
def main():
    checks=[]
    for k in ['flat','near','texture','ring','pure','fine']:
        x,F,a,sp=source(k,3);v,_,_=variants(x,sp,area2(x));plan=make_plan(x,v['fixed_residual'],sp,'fixed_residual');assert make_plan(x,v['fixed_residual'],sp,'fixed_residual').key==plan.key;assert make_plan(x,v['fixed_residual'],sp,'fixed_guided').key!=plan.key
        for m in MODES:
            for c in [False,True]:
                out=plan.render(m,.7,c);tiled=plan.tiled(m,.7,c);preview=plan.preview(m,.7,c);assert np.array_equal(tiled,out);assert np.array_equal(preview,area2(out));assert np.array_equal(plan.render(m,0,c),x);checks.append(dict(kind=k,mode=m,component=c,tile_max=float(abs(tiled-out).max()),preview_max=float(abs(preview-area2(out)).max())))
    rows=[]
    for tag,path,s,mode in [('yellow','_DSF9281(1).jpg',(.55,.85),'L+'),('red','IMGP1299.JPG',(.45,.51),'hue'),('glass','_DSF9353(1).JPG',(.42,.69),'L+')]:
        x=load(Path('/mnt/data')/path);h,w=x.shape[:2];sp=(round(s[0]*(h-1)),round(s[1]*(w-1)));lo=area2(x);t=time.time();v,mm,ls=variants(x,sp,lo);guard=1-(1-mm['region_guard']/np.maximum(mm['region_route'],1e-12));guard=np.clip(guard,0,1);# recompute actual guard to avoid 0/0
        _,guard=calc(lo,ls);G=guided(x,lo,guard);q=lab(x,N);core=np.s_[sp[0]-6:sp[0]+7,sp[1]-6:sp[1]+7];green=np.s_[int(.48*h):int(.54*h),int(.43*w):int(.49*w)];d=edit(x,mode);ds={'base':v['base'][...,None]*d,'native':v['native'][...,None]*d,'fixed_bilinear':v['fixed_bilinear'][...,None]*d,'fixed_residual':v['fixed_residual'][...,None]*d,'fixed_guard':v['fixed_residual'][...,None]*d*G[...,None],'fixed_component_guard':old.component(x,v['fixed_residual'],mode)*G[...,None]}
        def strength(z,k):return float(old.norm(lab(perceptual_y(x[core]+k*z[core],WEIGHTS['sRGB'],N),N)-q[core]).mean())
        target=strength(ds['base'],1)
        for name,z in ds.items():
            match=strength(z,3)>=target;k=brentq(lambda k:strength(z,k)-target,0,3) if match else 3;out=perceptual_y(x+k*z,WEIGHTS['sRGB'],N);dd=lab(out,N)-q;hf=dd-gf(dd,(2,2,0));r=dict(tag=tag,method=name,matched=bool(match),amount=k,core=strength(z,k),green_dL=float(dd[green][...,0].mean()),hf=rms(hf));rows.append(r);png(out,P/f'r34_{tag}_{name}.png')
        log('real',tag,time.time()-t,rows[-6:])
    result={'cache_checks':checks,'real':rows};(P/'render_results.json').write_text(json.dumps(result,indent=2,allow_nan=False));log('checks',len(checks),'all exact')
if __name__=='__main__':main()
