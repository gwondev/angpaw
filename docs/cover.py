"""Draws the cover image from the running site's own packets: python3 cover.py  (needs a built app and Playwright)"""
import asyncio, os, re, base64
from playwright.async_api import async_playwright
H=os.path.dirname(os.path.abspath(__file__)); APP=os.path.join(H,'..','app'); b64=lambda p:base64.b64encode(open(p,'rb').read()).decode()
PICK=[(1,'cny','Farid','Kopi'),(2,'raya','Kak Ros','Oyen'),(0,'deepavali','Priya','Bulan'),(3,'birthday','Mei Ling','Milo')]
own=lambda s,i:re.sub(r'\b(m[a-z0-9]{6})(p|f)?\b(?=[")])',lambda m:f'k{i}'+m.group(1)+(m.group(2) or ''),s)   # each packet keeps its own pattern ids
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={'width':1280,'height':900}); await pg.goto('file://'+os.path.join(APP,'dist/preview.html')); await pg.wait_for_selector('form'); S=[]
        order=['belanja','cny','raya','deepavali','birthday']
        for k,occ,who,pet in PICK:
            await pg.click(f'.thumb >> nth={k}'); await pg.wait_for_selector('.stage .note'); await pg.wait_for_timeout(900); await pg.click(f'.occ label >> nth={order.index(occ)}'); await pg.fill('input[maxlength="24"]',who); await pg.fill('input[maxlength="18"]',pet); await pg.wait_for_timeout(150)
            S.append(await pg.evaluate("document.querySelector('.stage svg.packet').outerHTML"))
        css=open(os.path.join(APP,'dist/app.css')).read(); 
        for n in ('caprasimo','figtree'): css=css.replace(f'fonts/{n}.woff2',f"data:font/woff2;base64,{b64(os.path.join(APP,'dist/fonts/'+n+'.woff2'))}")
        fan=''.join(f'<div style="left:{x}px;top:{y}px;transform:rotate({r}deg);z-index:{z}">{s}</div>' for s,(x,y,r,z) in zip([own(s,i) for i,s in enumerate(S)],((446,124,-9,1),(606,92,-2,2),(770,98,5,3),(920,136,11,4))))
        await pg.set_content(f"""<style>{css} html,body{{margin:0;height:600px;width:1200px;overflow:hidden}} .c{{position:absolute;inset:0;padding:0 56px;display:flex;flex-direction:column;justify-content:center}} .c h1{{font:400 86px/1 Caprasimo;color:#fff;margin:0 0 18px;letter-spacing:-.01em}} .c p{{font:600 27px/1.3 Figtree;color:#E3F1EC;margin:0;max-width:370px}} .fan div{{position:absolute;width:270px}} .fan svg{{width:270px;height:auto;filter:drop-shadow(0 10px 14px rgba(4,30,24,.45))}} .bar{{position:absolute;left:0;right:0;bottom:0;height:16px;background:#6B3A1E}}</style><div class="c"><h1>AngPaw</h1><p>Your pet on a money packet. Every friend who opens it feeds a rescue.</p></div><div class="fan">{fan}</div><div class="bar"></div>""")
        await pg.set_viewport_size({'width':1200,'height':600}); await pg.wait_for_timeout(500); await pg.screenshot(path=os.path.join(H,'cover.png')); await b.close()
asyncio.run(main())
