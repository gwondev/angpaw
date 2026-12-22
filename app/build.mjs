import { build } from 'esbuild'; import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync, readdirSync } from 'node:fs';
rmSync('dist', { recursive: true, force: true }); mkdirSync('dist/fonts', { recursive: true }); cpSync('public', 'dist', { recursive: true });
cpSync('node_modules/@fontsource/caprasimo/files/caprasimo-latin-400-normal.woff2', 'dist/fonts/caprasimo.woff2'); cpSync('node_modules/@fontsource-variable/figtree/files/figtree-latin-wght-normal.woff2', 'dist/fonts/figtree.woff2');
cpSync('src/wait_model.json', 'dist/wait_model.json'); // the file the notebook writes, published so that anyone can compare the two
const o = { entryPoints: ['src/main.jsx'], bundle: true, minify: true, format: 'esm', target: 'es2022', jsxFactory: 'h', jsxFragment: 'Fragment', loader: { '.json': 'json' }, write: false };
const js = (await build(o)).outputFiles[0].text, css = (await build({ entryPoints: ['src/app.css'], bundle: true, minify: true, external: ['fonts/*'], write: false })).outputFiles[0].text;
writeFileSync('dist/app.js', js); writeFileSync('dist/app.css', css); writeFileSync('dist/index.html', readFileSync('src/index.html', 'utf8').replaceAll('SITE_URL', (process.env.SITE || '').replace(/\/$/, ''))); // SITE=https://your.address makes link previews show a picture
 console.log('app.js', (js.length / 1024).toFixed(0) + ' KB', 'css', (css.length / 1024).toFixed(0) + ' KB');
if (process.argv.includes('--single')) { // one self-contained file for previews: everything inline, service runs in the browser
  const b64 = f => readFileSync(f).toString('base64'), A = {}; for (const d of ['pets', 'try']) for (const f of readdirSync('dist/' + d)) A[`${d}/${f}`] = 'data:image/jpeg;base64,' + b64(`dist/${d}/${f}`);
  const c2 = css.replace(/url\(fonts\/(\w+)\.woff2\)/g, (_, n) => `url(data:font/woff2;base64,${b64(`dist/fonts/${n}.woff2`)})`);
  const pre = `const U=(s,t)=>URL.createObjectURL(new Blob([Uint8Array.from(atob(s),c=>c.charCodeAt(0))],{type:t}));globalThis.__LOCAL__=1;globalThis.__DEMO__=${readFileSync('dist/demo.json', 'utf8')};globalThis.__ASSETS__=${JSON.stringify(A)};globalThis.__PAWB__=["${b64('dist/pawnet.wasm')}","${b64('dist/pawcut.paw')}"];`;
  writeFileSync('dist/preview.html', readFileSync('dist/index.html', 'utf8').replace('<link rel="stylesheet" href="app.css">', () => `<style>${c2}</style>`).replace('<script type="module" src="app.js"></script>', () => `<script>${pre}</script><script type="module">${js.replace(/<\/script/g, '<\\/script')}</script>`)); console.log('preview.html', (readFileSync('dist/preview.html').length / 1e6).toFixed(1) + ' MB');
}
