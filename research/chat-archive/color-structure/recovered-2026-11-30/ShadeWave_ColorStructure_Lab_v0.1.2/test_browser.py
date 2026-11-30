from playwright.sync_api import sync_playwright
from pathlib import Path
import json,sys
root=Path(__file__).parent
photo=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data/color_wheel_p0/A_original.png')
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']); page=b.new_page(viewport={'width':1440,'height':900});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.set_content((root/'index.html').read_text());page.locator('#file').set_input_files(str(photo));page.wait_for_function('labTest.getPixels().W>0');page.wait_for_timeout(200)
 def same():return page.evaluate('()=>{const {source,output}=labTest.getPixels();return source.every((v,i)=>v===output[i])}')
 assert same();c=page.locator('#photo');box=c.bounding_box()
 for x,y in [(0.85,.56),(.18,.42),(.45,.18)]:
  page.mouse.click(box['x']+x*box['width'],box['y']+y*box['height']);page.wait_for_timeout(150)
 st=page.evaluate('labTest.getState()');print('anchors',[(a['id'],round(a['h'],2),round(a['C'],3)) for a in st['anchors']]);assert len(st['anchors'])==3;assert same()
 page.locator('#wheel [data-node=A]').click(force=True);page.locator('#lum').click();cv=page.locator('#curve').bounding_box();page.mouse.click(cv['x']+cv['width']*.50,cv['y']+cv['height']*.32);page.wait_for_timeout(300);assert not same();assert len(page.evaluate('labTest.getState().anchors[0].lum'))==3
 page.locator('#curveReset').click(button='right');page.wait_for_timeout(300);assert same();page.locator('#sat').click();page.mouse.click(cv['x']+cv['width']*.50,cv['y']+cv['height']*.60);page.wait_for_timeout(300);assert not same();page.locator('#curveReset').click(button='right');page.wait_for_timeout(300);assert same()
 a=page.locator('#wheel [data-node=A] circle').bounding_box();w=page.locator('#wheel').bounding_box();page.mouse.move(a['x']+a['width']/2,a['y']+a['height']/2);page.mouse.down();page.mouse.move(w['x']+w['width']*.82,w['y']+w['height']*.5,steps=3);page.mouse.up();page.wait_for_timeout(400);assert not same();page.locator('#undo').click();page.wait_for_timeout(400);assert same()
 page.locator('#fallback button',has_text='A–B').click() if page.locator('#fallback button',has_text='A–B').count() else page.locator('#wheel [data-pair="A–B"]').click(force=True);page.locator('#sep').fill('35');page.wait_for_timeout(600);assert not same();assert page.evaluate('labTest.getState().pairs["A–B"]')==35
 page.locator('#before').click();assert page.evaluate('()=>{let v=document.querySelector("#photo").getContext("2d").getImageData(0,0,labTest.getPixels().W,labTest.getPixels().H).data;return v.every((x,i)=>x===labTest.getPixels().source[i])}');page.locator('#after').click();page.screenshot(path=str(root/'screenshot.png'));print('status',page.locator('#status').inner_text());print('chips',page.locator('#realPalette .chip').count());assert page.locator('#realPalette .chip').count()==9;assert page.locator('#refPalette .chip').count()==9
 with page.expect_download() as d:page.locator('#save').click()
 assert d.value.suggested_filename.endswith('.png');page.locator('#plus').click();assert page.locator('#zoomLabel').inner_text()=='135%';page.locator('#fit').click();page.locator('#reset').click();page.wait_for_timeout(300);assert same();assert not errors,errors
 print('PASS: load, no-op, 3 picks, both curves, drag, undo, separation, palettes, before/after, export, zoom, reset; no page errors');b.close()
