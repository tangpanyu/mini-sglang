// Usage: node tests/browser.mjs http://127.0.0.1:PORT /abs/path/validation
// Needs Node 22 and Chrome; uses an isolated, temporary browser profile.
import {spawn} from 'node:child_process';
import {mkdtemp,readFile,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {pathToFileURL,fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';

const base=process.argv[2], artifacts=resolve(process.argv[3]);
assert(base&&artifacts,'provide server URL and fixture directory');
const profile=await mkdtemp(join(tmpdir(),'sass-tool-qa-'));
const browser=spawn(process.env.CHROME||'/usr/bin/google-chrome',['--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--no-default-browser-check','--disable-background-networking','--disable-component-update','--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank'],{stdio:'ignore'});
const pause=ms=>new Promise(r=>setTimeout(r,ms));
let ws;
try {
  let port;for(let n=0;n<100;n++){try{port=(await readFile(join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0];break}catch{await pause(100)}}
  assert(port,'Chrome started');
  const targets=await(await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  ws=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);await new Promise((r,j)=>{ws.onopen=r;ws.onerror=j});
  let serial=0;const pending=new Map(),errors=[];
  ws.onmessage=e=>{const v=JSON.parse(e.data);if(v.method==='Runtime.exceptionThrown')errors.push(v.params);if(v.id){const p=pending.get(v.id);pending.delete(v.id);v.error?p.reject(v.error):p.resolve(v.result)}};
  function send(method,params={}){return new Promise((resolve,reject)=>{const id=++serial;pending.set(id,{resolve,reject});ws.send(JSON.stringify({id,method,params}))})}
  async function evaluate(expression){const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});assert(!r.exceptionDetails,JSON.stringify(r.exceptionDetails));return r.result.value}
  async function until(expression,ms=90000){const start=Date.now();while(Date.now()-start<ms){if(await evaluate(expression))return;await pause(100)}throw Error('Timed out: '+expression)}
  async function capture(name){const result=await send('Page.captureScreenshot',{format:'png'});await writeFile(join(artifacts,name),Buffer.from(result.data,'base64'))}
  await send('Runtime.enable');await send('Page.enable');await send('Emulation.setDeviceMetricsOverride',{width:1600,height:1050,deviceScaleFactor:1,mobile:false});
  await send('Page.navigate',{url:base});await until("document.querySelector('#environment')?.textContent.includes('已就绪')");
  await capture('tool-import.png');
  // File selection is a path on the machine running the local server.
  await evaluate(`document.querySelector('#binary').value=${JSON.stringify(join(artifacts,'two-arch.so'))};document.querySelector('#import-form').requestSubmit()`);
  await until("!busy&&document.querySelectorAll('#image option').length===2");
  assert.equal(await evaluate("document.querySelectorAll('#kernels .kernel').length"),2);
  const image=await evaluate("project.images.find(i=>i.arch==='sm_90a').id");
  await evaluate(`document.querySelector('#image').value=${JSON.stringify(image)};document.querySelector('#image').dispatchEvent(new Event('change'));document.querySelector('#filter').value='branch_sum';document.querySelector('#filter').dispatchEvent(new Event('input'))`);
  assert.equal(await evaluate("document.querySelectorAll('#kernels .kernel').length"),1);
  await evaluate("document.querySelector('#kernels .kernel').click()");
  await evaluate(`document.querySelector('#roots').value=${JSON.stringify(fileURLToPath(new URL('.',import.meta.url)))}`);
  await capture('tool-kernel-selection.png');
  await evaluate("document.querySelector('#build').click()");
  await until("!busy&&!document.querySelector('#reader').classList.contains('hidden')&&document.querySelector('#viewer').contentDocument?.querySelector('#list .item')");
  assert.match(await evaluate("document.querySelector('#report-summary').textContent"),/sm_90a.*源码 1\/1/);
  await evaluate("document.querySelector('#viewer').contentDocument.querySelector('#entry').click()");
  await until("!!document.querySelector('#viewer').contentDocument.querySelector('#sass-code tr')");
  await evaluate("document.querySelector('#viewer').contentDocument.querySelector('#toggle-ptx').click()");
  assert(await evaluate("!document.querySelector('#viewer').contentDocument.querySelector('#ptx-pane').classList.contains('hidden')"));
  await capture('tool-reader.png');
  const reportURL=await evaluate("document.querySelector('#standalone').href");
  const downloadURL=await evaluate("document.querySelector('#download').href");
  const response=await fetch(downloadURL);assert.equal(response.status,200);assert.match(response.headers.get('content-disposition'),/attachment/);
  const html=await response.text();assert.match(html,/branch_sum/);const offline=join(artifacts,'exported-offline.html');await writeFile(offline,html);
  await send('Page.navigate',{url:pathToFileURL(offline).href});
  await until("!!document.querySelector('#list .item')");
  await evaluate("document.querySelector('#entry').click()");await until("!!document.querySelector('#sass-code tr')");
  assert.match(await evaluate("document.querySelector('#source-code').textContent"),/branch_sum/);
  // A cubin without debug lines must still be a usable SASS reader.
  const backend=JSON.parse(await readFile(join(artifacts,'backend-validation.json'),'utf8'));
  const noLines=backend.find(r=>r.binary==='no-lines.cubin').report;
  await send('Page.navigate',{url:base+noLines.url});await until("!!document.querySelector('#list .item')");
  assert(await evaluate("document.querySelector('#toggle-ptx').disabled"));
  await evaluate("document.querySelector('#entry').click()");await until("!!document.querySelector('#sass-code tr')");
  assert.match(await evaluate("document.querySelector('#source-code').textContent"),/没有提供/);
  // Missing binary, unauthorized actions and traversal fail explicitly.
  await send('Page.navigate',{url:base});await until("document.querySelector('#environment')?.textContent.includes('已就绪')");
  await evaluate("document.querySelector('#binary').value='/does-not-exist.cubin';document.querySelector('#import-form').requestSubmit()");
  await until("!busy&&document.querySelector('#status').classList.contains('error')");
  assert.match(await evaluate("document.querySelector('#status').textContent"),/不存在/);
  const unauthorized=await fetch(base+'/api/inspect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({binary:'/anything'})});assert.equal(unauthorized.status,403);
  const traversal=await fetch(base+'/reports/%2e%2e%2f%2e%2e%2fetc/passwd');assert.equal(traversal.status,404);
  assert.equal(errors.length,0,JSON.stringify(errors));
  const result={passed:true,reportURL,checks:['import new dual-architecture .so through UI','list/select/filter kernels','SM90a report with embedded source and PTX','basic-block reader in iframe','download standalone HTML and open offline','no-lineinfo cubin still displays SASS','missing file error','unauthorized POST rejected','report traversal rejected','zero browser exceptions']};
  await writeFile(join(artifacts,'browser-validation.json'),JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
} finally {
  if(ws)ws.close();browser.kill('SIGTERM');
  await new Promise(r=>{if(browser.exitCode!==null)return r();browser.once('exit',r);setTimeout(r,3000)});
  await rm(profile,{recursive:true,force:true});
}
