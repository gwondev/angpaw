"""Sends a real automated browser (Playwright) at a running demo in eight styles and counts how many opens are stopped. Only use it on your own copy."""
import asyncio, json, random, urllib.request
from playwright.async_api import async_playwright
B='http://127.0.0.1:8787'
def post(p,d): return json.loads(urllib.request.urlopen(urllib.request.Request(B+'/api'+p,json.dumps(d).encode(),{'content-type':'application/json'})).read())
def drop(): return post('/packets',dict(kind='drop',sponsor='Bot test',amount=6000,friends=60,split='equal',tipPct=15,method='duitnow',occasion='belanja',msg='x'))['id']
def held(): return json.loads(urllib.request.urlopen(B+'/api/guard').read())['opens']
async def one(b,pid,mode):
    c=await b.new_context(viewport={'width':1100,'height':800}); pg=await c.new_page(); await pg.goto(f'{B}/#/p/{pid}'); await pg.wait_for_selector('.sheet .btn.main'); await pg.click('.sheet .btn.main'); await pg.wait_for_selector('.hand .btn')
    if mode=='fast': await pg.click('.hand .btn >> nth=0')
    elif mode=='js': await pg.evaluate("document.querySelector('.hand .btn').click()")
    elif mode=='slow': await pg.wait_for_timeout(4000); await pg.click('.hand .btn >> nth=1')
    else: # a careful script: waits, wanders with the mouse, clicks off-centre
        await pg.locator('.hand .btn >> nth=2').scroll_into_view_if_needed(); await pg.wait_for_timeout(700); box=await pg.locator('.hand .btn >> nth=2').bounding_box()
        for k in range(12): await pg.mouse.move(200+60*k+random.random()*30,300+random.random()*200); await pg.wait_for_timeout(200)
        await pg.mouse.click(box['x']+box['width']*(.25+.5*random.random()),box['y']+box['height']*(.3+.4*random.random()))
    await pg.wait_for_selector('.board, .stage.fed'); await c.close()
async def main():
    async with async_playwright() as p:
        for name,args in (('automation flag on',[]),('automation flag hidden',['--disable-blink-features=AutomationControlled'])):
            b=await p.chromium.launch(args=args)
            for mode in ('js','fast','slow','careful'):
                pid=drop(); a=held(); 
                for _ in range(5): await one(b,pid,mode)
                z=held(); print(f"{name:24s} {mode:8s} stopped {z['checking']-a['checking']} of {z['total']-a['total']}",flush=True)
            await b.close()
asyncio.run(main())
