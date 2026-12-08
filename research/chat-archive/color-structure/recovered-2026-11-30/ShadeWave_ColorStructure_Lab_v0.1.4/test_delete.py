from pathlib import Path
from playwright.sync_api import sync_playwright
import sys
root=Path(__file__).parent
photo=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data/color_wheel_p0/A_original.png')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']); page=b.new_page(viewport={'width':1440,'height':900});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.set_content((root/'index.html').read_text());page.locator('#file').set_input_files(str(photo));page.wait_for_function('labTest.getPixels().W>0');
 page.evaluate('()=>{let {W,H}=labTest.getPixels();for(let [x,y] of [[.85,.56],[.18,.42],[.45,.18]])labTest.pickColor(Math.floor(W*x),Math.floor(H*y))}')
 state=lambda:page.evaluate('labTest.getState()')
 page.evaluate("selectAnchor('A');selectPair('B–C')");page.locator('#sep').fill('35');page.evaluate("selectPair('A–B')");page.locator('#sep').fill('25');page.evaluate("selectPair('B–C')")
 # Deleting an unselected anchor keeps selected A? Delete C, leaves A selected and A–B edit intact.
 prev=state();page.locator('#wheel [data-node=C] circle').click(button='right',force=True);assert [a['id'] for a in state()['anchors']]==['A','B'],state();assert state()['selected']=='A';assert state()['pairs']=={'A–B':25},state();assert state()['pair']=='A–B'
 page.locator('#undo').click();assert state()==prev
 # Delete B via fallback if crowded, else wheel. Keep A selected.
 if page.locator('#fallback button').filter(has_text='B').count() and page.locator('#fallback button').get_by_text('B',exact=True).count():
  page.locator('#fallback button').get_by_text('B',exact=True).click(button='right')
 else:page.locator('#wheel [data-node=B] circle').click(button='right',force=True)
 assert [a['id'] for a in state()['anchors']]==['A','C'],state();assert state()['pairs']=={}
 page.locator('#wheel [data-node=A] circle').click(button='right',force=True);assert state()['selected']=='C';assert state()['pair'] is None;assert page.locator('#sep').is_disabled()
 page.locator('#wheel [data-node=C] circle').click(button='right',force=True);assert state()['anchors']==[] and state()['selected'] is None;page.wait_for_function('labTest.getPixels().source.every((v,i)=>v===labTest.getPixels().output[i])')
 page.locator('#undo').click();assert state()['selected']=='C';assert len(state()['anchors'])==1
 assert not errors,errors;print('PASS: right-click direct target, pair cleanup, preserve other selection and edits, fallback deletion, delete last, exact no-op, undo; no page errors');b.close()
