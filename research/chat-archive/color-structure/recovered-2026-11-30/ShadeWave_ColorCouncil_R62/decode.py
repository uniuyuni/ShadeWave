import ctypes as c, numpy as np
from PIL import Image,ImageCms
from pathlib import Path
l=c.CDLL('libraw.so.23'); P=c.c_void_p
for n,args,r in [('init',[c.c_uint],P),('open_file',[P,c.c_char_p],c.c_int),('unpack',[P],c.c_int),('dcraw_process',[P],c.c_int),('dcraw_make_mem_image',[P,c.POINTER(c.c_int)],P),('dcraw_clear_mem',[P],None),('close',[P],None),('set_output_bps',[P,c.c_int],None),('set_output_color',[P,c.c_int],None),('set_no_auto_bright',[P,c.c_int],None),('set_gamma',[P,c.c_int,c.c_float],None)]:
 f=getattr(l,'libraw_'+n);f.argtypes=args;f.restype=r
class Header(c.Structure):
 _fields_=[('type',c.c_int),('height',c.c_ushort),('width',c.c_ushort),('colors',c.c_ushort),('bits',c.c_ushort),('size',c.c_uint)]
for name in ['IMGP1241.PEF','IMGP1239.PEF','IMGP1322.PEF','IMGP1508.PEF','IMGP1620.PEF']:
 p=l.libraw_init(0)
 for f,args in [('open_file',[str(Path('/mnt/data')/name).encode()]),('unpack',[])]:
  e=getattr(l,'libraw_'+f)(p,*args); assert e==0,(name,f,e)
 l.libraw_set_output_bps(p,16);l.libraw_set_output_color(p,1);l.libraw_set_no_auto_bright(p,1);l.libraw_set_gamma(p,0,1);l.libraw_set_gamma(p,1,1)
 assert l.libraw_dcraw_process(p)==0
 e=c.c_int();q=l.libraw_dcraw_make_mem_image(p,c.byref(e));assert q and not e.value
 h=Header.from_address(q); print(name,h.width,h.height,h.colors,h.bits,h.size,flush=True)
 a=np.frombuffer(c.string_at(q+c.sizeof(Header),h.size),dtype=np.uint16).reshape(h.height,h.width,h.colors).copy();l.libraw_dcraw_clear_mem(q);l.libraw_close(p)
 # resize in linear light, preserving 16-bit precision during processing
 from scipy.ndimage import zoom,gaussian_filter
 scale=2048/max(a.shape[:2]);x=a.astype(np.float32)/65535;del a
 x=zoom(gaussian_filter(x,(.5/scale,.5/scale,0)),(scale,scale,1),order=1);np.save('/mnt/data/r62/'+Path(name).stem+'.npy',x)
 v=np.where(x<=.0031308,12.92*x,1.055*np.maximum(x,0)**(1/2.4)-.055);im=Image.fromarray(np.uint8(np.rint(np.clip(v,0,1)*255)));im.save('/mnt/data/r62/'+Path(name).stem+'.jpg',quality=96,icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes());im.thumbnail((640,640));im.save('/mnt/data/r62/'+Path(name).stem+'_preview.jpg',quality=90)
