import ctypes as ct, numpy as np, pathlib, sys
lib=ct.CDLL('libraw.so.23'); P=ct.c_void_p; I=ct.c_int
for k,args,ret in [('init',[ct.c_uint],P),('open_file',[P,ct.c_char_p],I),('unpack',[P],I),('raw2image',[P],I),('subtract_black',[P],None),('close',[P],None),('get_iheight',[P],I),('get_iwidth',[P],I),('get_raw_height',[P],I),('get_raw_width',[P],I),('get_color_maximum',[P],I),('get_cam_mul',[P,I],ct.c_float),('get_rgb_cam',[P,I,I],ct.c_float),('COLOR',[P,I,I],I),('version',[],ct.c_char_p)]:
 f=getattr(lib,'libraw_'+k);f.argtypes=args;f.restype=ret;globals()[k]=f

def read(path):
 p=init(0)
 try:
  for fn,args in [(open_file,[str(path).encode()]),(unpack,[]),(raw2image,[])]:
   r=fn(p,*args);assert r==0,(fn,r)
  h,w=get_iheight(p),get_iwidth(p); white=get_color_maximum(p)
  wb=np.array([get_cam_mul(p,c) for c in range(4)]);mat=np.array([[get_rgb_cam(p,i,j) for j in range(4)] for i in range(3)])
  ptr=ct.cast(p,ct.POINTER(ct.POINTER(ct.c_ushort)))[0];im=np.ctypeslib.as_array(ptr,shape=(h*w*4,)).reshape(h,w,4)
  pat=np.array([[COLOR(p,i,j) for j in range(6)] for i in range(6)])
  print(path,version(),h,w,white,wb,mat,pat, 'image',im[:2,:3],flush=True)
  # get samples with nonzero CFA code (zero-valued sites rare; use CFA pattern verified below)
  for c in range(4):
   a=im[...,c];v=a[a>0];print('raw channel',c,len(v), np.percentile(v,[0,1,50,99,99.9,100]) if len(v) else [],'at white',int((v>=white).sum()),flush=True)
  subtract_black(p);wh2=get_color_maximum(p);print('after subtract',wh2,im[:2,:3],flush=True)
  for c in range(4):
   a=im[...,c];v=a[a>0];print('black sub channel',c,len(v), np.percentile(v,[0,1,50,99,99.9,100]) if len(v) else [],flush=True)
 finally:close(p)
if __name__=='__main__':
 for p in sys.argv[1:]:read(p)
