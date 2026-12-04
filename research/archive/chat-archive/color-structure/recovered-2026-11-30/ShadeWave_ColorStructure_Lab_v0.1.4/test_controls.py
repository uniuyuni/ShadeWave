from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
root=Path(__file__).parent
photo=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data/color_wheel_p0/A_original.png')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']);page=b.new_page(viewport={'width':1440,'height':900});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 # actual opacity and visual palette comparison, not a CSS approximation
 for version in ['color_structure_lab','color_structure_lab_v011','color_structure_lab_v012']:
  if not (root.parent/version/'index.html').exists():continue
  page.close();page=b.new_page(viewport={'width':1440,'height':900});page.set_content((root.parent/version/'index.html').read_text());page.wait_for_function('document.querySelector("#wheel image") !== null')
  print(version,page.evaluate('''async()=>{let im=new Image;im.src=document.querySelector('#wheel image').getAttribute('href');await im.decode();let c=document.createElement('canvas');c.width=c.height=640;let x=c.getContext('2d');x.drawImage(im,0,0);return [[320,100],[540,320],[320,540],[100,320]].map(([a,b])=>Array.from(x.getImageData(a,b,1,1).data))}'''))
 page.close();page=b.new_page(viewport={'width':1440,'height':900});page.on('pageerror',lambda e:errors.append(str(e)));page.set_content((root/'index.html').read_text());page.locator('#file').set_input_files(str(photo));page.wait_for_function('labTest.getPixels().W>0');page.wait_for_timeout(150)
 page.evaluate('labTest.pickColor(Math.floor(labTest.getPixels().W*.85), Math.floor(labTest.getPixels().H*.56))');page.locator('#lum').click();cv=page.locator('#curve').bounding_box();page.mouse.click(cv['x']+cv['width']*.50,cv['y']+cv['height']*.32);page.wait_for_timeout(200)
 state=lambda:page.evaluate('labTest.getState()')
 before=state()['anchors'][0]['lum'];assert len(before)==3
 page.locator('#curveReset').click();assert state()['anchors'][0]['lum']==before
 page.locator('#curve [data-knot="1"]').click(button='right');assert state()['anchors'][0]['lum']==[[0,0],[1,1]]
 page.mouse.click(cv['x']+cv['width']*.50,cv['y']+cv['height']*.32);page.wait_for_timeout(200);page.locator('#curveReset').click(button='right');assert state()['anchors'][0]['lum']==[[0,0],[1,1]]
 # curve smoothness numerical tests, including random highly nonuniform knots
 stats=page.evaluate('''()=>{let {curveAt,curveSlopes}=labTest,seed=1234,r=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296),err=0,minDiff=1,maxKnot=0;for(let i=0;i<=1000;i++){let x=i/1000;err=Math.max(err,Math.abs(curveAt([[0,0],[.5,.7],[1,1]],x)-(x+.8*x*(1-x))))}for(let t=0;t<1800;t++){let n=3+Math.floor(r()*6),xx=[0,...Array.from({length:n-2},r).sort((a,b)=>a-b),1],yy=[0,...Array.from({length:n-2},r).sort((a,b)=>a-b),1],p=xx.map((x,i)=>[x,yy[i]]),m=curveSlopes(p);for(let i=0;i<n;i++)maxKnot=Math.max(maxKnot,Math.abs(curveAt(p,p[i][0],m)-p[i][1]));let prev=curveAt(p,0,m);for(let i=1;i<=400;i++){let v=curveAt(p,i/400,m);minDiff=Math.min(minDiff,v-prev);prev=v}}return {quadraticMaxError:err,minSampleIncrement:minDiff,maxKnotError:maxKnot}}''');print('curve',stats);assert stats['quadraticMaxError']<1e-12 and stats['minSampleIncrement']>=-1e-12 and stats['maxKnotError']<1e-12
 a=page.locator('#wheel [data-node=A] circle').bounding_box();w=page.locator('#wheel').bounding_box();page.mouse.move(a['x']+a['width']/2,a['y']+a['height']/2);page.mouse.down();page.mouse.move(w['x']+w['width']*.82,w['y']+w['height']*.5,steps=3);page.mouse.up();page.wait_for_timeout(250);assert abs(state()['anchors'][0]['d'])>1
 a=page.locator('#wheel [data-node=A] circle').bounding_box();page.mouse.dblclick(a['x']+a['width']/2,a['y']+a['height']/2,delay=60);page.wait_for_timeout(250);assert state()['anchors'][0]['d']==0,state()
 page.locator('#undo').click();assert abs(state()['anchors'][0]['d'])>1
 a=page.locator('#wheel [data-node=A] circle').bounding_box();page.mouse.dblclick(a['x']+a['width']/2,a['y']+a['height']/2,delay=60);page.wait_for_timeout(250);assert state()['anchors'][0]['d']==0
 page.mouse.click(cv['x']+cv['width']*.50,cv['y']+cv['height']*.32);page.wait_for_timeout(500);page.screenshot(path=str(root/'controls.png'));assert not errors,errors
 print('PASS right-only reset, right-click deletion, double-click hue restore, undo, quadratic arc, monotonic samples, no page errors');b.close()
