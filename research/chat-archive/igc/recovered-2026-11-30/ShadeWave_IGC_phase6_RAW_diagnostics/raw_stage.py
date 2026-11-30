from raw_probe import *
import json
# LibRaw developer's reported X-T5 rgb_cam (rounded, normalized rows)
XT5=np.array([[1.2560,-.0421,-.2139],[-.1496,1.5498,-.4001],[.0046,-.3618,1.3572]])
XT5/=XT5.sum(1)[:,None]
Y=np.array([.2126390059,.7151686788,.0721923154])
def probe(path):
 p=init(0)
 try:
  for fn,args in [(open_file,[str(path).encode()]),(unpack,[]),(raw2image,[])]:
   r=fn(p,*args);assert r==0,(fn,r)
  h,w=get_iheight(p),get_iwidth(p);white=get_color_maximum(p);wb=np.array([get_cam_mul(p,c) for c in range(4)]);wb/=wb[1];mat=np.array([[get_rgb_cam(p,i,j) for j in range(4)] for i in range(3)])
  ptr=ct.cast(p,ct.POINTER(ct.POINTER(ct.c_ushort)))[0];im=np.ctypeslib.as_array(ptr,shape=(h*w*4,)).reshape(h,w,4)
  pat=np.array([[COLOR(p,i,j) for j in range(6)] for i in range(6)]);B=24;hh=h//B;ww=w//B
  count=np.zeros(4,int);sat=count.copy();maxval=count.copy();near=count.copy();plateau=count.copy();sblocks=np.zeros((hh,ww,4),bool);avg=np.zeros((hh,ww,4));num=count.copy()
  # Actual CFA samples, including zeros. Verify pattern against sparse channels.
  for i in range(6):
   for j in range(6):
    c=pat[i,j];v=im[i::6,j::6,c];count[c]+=v.size;sat[c]+=(v>=white).sum();near[c]+=(v>=white-64).sum();maxval[c]=max(maxval[c],v.max())
    t=im[i:hh*B:6,j:ww*B:6,c].reshape(hh,B//6,ww,B//6);sblocks[:,:,c]|=(t>=white-64).any(axis=(1,3))
  for i in range(6):
   for j in range(6):
    c=pat[i,j];plateau[c]+=(im[i::6,j::6,c]==maxval[c]).sum()
  subtract_black(p);white2=get_color_maximum(p);wb_over=count.copy()*0
  for i in range(6):
   for j in range(6):
    c=pat[i,j];v=im[i::6,j::6,c];wb_over[c]+=(v*wb[c]>white2).sum();t=im[i:hh*B:6,j:ww*B:6,c].reshape(hh,B//6,ww,B//6);avg[:,:,c]+=t.mean(axis=(1,3));num[c]+=1
  avg/=np.maximum(num,1);avg/=white2
  if num[3]:avg[:,:,1]=(avg[:,:,1]+avg[:,:,3])/2
  cam=avg[:,:,:3]*wb[:3];ref=mat[:,:3] if not np.allclose(mat[:,:3],np.eye(3)) else XT5
  x=cam@ref.T;clean=~sblocks.any(axis=2)
  def f(z,m):return float(np.mean(z[m])) if m.any() else None
  def stage(z,m):return dict(negative=f(z.min(-1)<0,m),over1=f(z.max(-1)>1,m),either=f((z.min(-1)<0)|(z.max(-1)>1),m))
  y=x@Y; tone=x/(1+np.maximum(y,0))[...,None]
  report=dict(shape=[h,w],white=white,black_corrected_white=white2,counts=count.tolist(),sat=sat.tolist(),near64=near.tolist(),maxval=maxval.tolist(),at_channel_max=plateau.tolist(),wb=wb.tolist(),wb_over1=wb_over.tolist(),matrix=ref.tolist(),matrix_source='libraw runtime' if not np.allclose(mat[:,:3],np.eye(3)) else 'LibRaw developer reported X-T5 rgb_cam rounded and row-normalized',block_size=B,blocks=hh*ww,clean_blocks=int(clean.sum()),clean_wb_over1=f(cam.max(-1)>1,clean),linear_srgb_clean=stage(x,clean),tone_srgb_clean=stage(tone,clean))
  # exposure-independent chromaticity outside sRGB (negative channel in proxy), exposure dependent upper overflow
  for ev in [0,1,2]:
   z=x*2**ev;tt=z/(1+np.maximum(z@Y,0))[...,None];report[f'ev{ev}']=dict(before=stage(z,clean),after=stage(tt,clean))
  return report
 finally:close(p)
if __name__=='__main__':
 out={}
 for path in sys.argv[1:]:
  out[pathlib.Path(path).suffix+pathlib.Path(path).stem]=probe(path);print(path,json.dumps(list(out.values())[-1]),flush=True)
 pathlib.Path(__file__).with_name('raw_stage_metrics.json').write_text(json.dumps(out,indent=2))
