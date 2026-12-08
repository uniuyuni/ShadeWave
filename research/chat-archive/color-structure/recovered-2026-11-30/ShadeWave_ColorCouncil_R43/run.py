exec(open('/mnt/data/r41/run.py').read().split('for name,k in')[0].replace("out=Path('/mnt/data/r41')","out=Path('/mnt/data/r43')"))
# Same membership and linear RGB displacement as R42 F; fixed opposing response.
hi=smooth((L-a[0])/(1-a[0])); sh=smooth((a[0]-L)/a[0]);rows={}
for name,r in [('G_highlight',1+.75*hi),('H_shadow',1+.75*sh),('I_both',1+.75*(hi+sh))]:
 p=radial(x+3*(base*r)[...,None]*d,WEIGHTS['sRGB']);v=np.where(p<=.0031308,12.92*p,1.055*np.maximum(p,0)**(1/2.4)-.055);img=Image.fromarray(np.uint8(np.rint(np.clip(v,0,1)*255)));img.save(out/f'{name}.png');img.crop((900,100,1700,700)).save(out/f'{name}_crop.png');Image.fromarray(np.uint8(np.rint(np.clip(base*r/1.75,0,1)*255))).save(out/f'{name}_response.png');delta=lab(p,N)[...,0]-L;rows[name]={'core_dL':float(delta[core].mean()),'green_dL':float(delta[green].mean()),'shadow_dL':float(delta[L<.4].mean()),'highlight_dL':float(delta[L>.9].mean())};print(name,rows[name],flush=True);del p,v,delta,img
(out/'metrics.json').write_text(json.dumps({'anchor':a.tolist(),'boost':.75,'results':rows},indent=2))
