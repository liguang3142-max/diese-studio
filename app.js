const $=s=>document.querySelector(s), hint=$('#hint'), preview=$('#preview'), source=$('#a'), style=$('#b'), statusText=$('#availability'), dialog=$('dialog')
let endpoint='',selected=null,db,session,last
const names={microast:'MicroAST',adain:'AdaIN'}
async function check(){
 endpoint=''
 try{
 const cfg=await (await fetch('endpoint.json',{cache:'no-store',signal:AbortSignal.timeout(5000)})).json()
 if(!/^https:\/\/[a-z0-9-]+\.trycloudflare\.com$/.test(cfg.url))throw Error()
 const info=await (await fetch(cfg.url+'/status',{signal:AbortSignal.timeout(7000),credentials:'omit'})).json()
 if(info.app==='diese-studio'&&info.ready)endpoint=cfg.url
 }catch{}
 $('#online').textContent=endpoint?'进入在线工作台 ↗':'在线服务'
 statusText.textContent=endpoint?'在线服务可用 · 登录后可使用云端生成和账号作品库':'在线服务暂未连接 · 本机创作可用'
 if(endpoint&&!location.search.includes('local=1')&&!location.hash&&!selected&&!$('#run').disabled&&!dirty)location.replace(endpoint)
}
let dirty=false
check()
$('#online').onclick=()=>{if(endpoint)return location.assign(endpoint);$('#message').textContent='服务器暂未连接。注册登录、云端生成、任务中心和账号作品库需要服务器在线。你可以继续在本机创作。';dialog.showModal()}
$('#retry').onclick=async()=>{dialog.close();await check();$('#online').click()}
function reset(){dirty=true;selected=null;preview.src=source.src;$('#results').replaceChildren();$('#caption').textContent='原图预览'}
document.querySelectorAll('input[type=file]').forEach(input=>input.onchange=async()=>{
 const file=input.files[0];if(!file)return
 const url=URL.createObjectURL(file),test=new Image();test.src=url
 try{await test.decode();const img=input.previousElementSibling;if(img.src.startsWith('blob:'))URL.revokeObjectURL(img.src);img.src=url;reset()}catch{URL.revokeObjectURL(url);hint.textContent='无法读取图片，请选择 JPG 或 PNG。'}
})
document.querySelectorAll('[data-img]').forEach(b=>b.onclick=()=>{style.src=b.dataset.img;reset()})
$('#power').oninput=e=>$('output').value=e.target.value+'%'
function show(item){
 selected=item;preview.src=item.out;$('#caption').textContent=names[item.mode]+' · '+item.strength+'%';$('#compare').textContent='查看原图'
 $('#results').replaceChildren()
 for(const o of item.group||[item]){
 const btn=document.createElement('button');btn.textContent=names[o.mode];btn.onclick=()=>show(o);btn.className=o===item?'active':'';$('#results').append(btn)
 }
 const link=document.createElement('a');link.href=item.out;link.download='叠色-'+item.mode+'.png';link.textContent='下载 PNG ↓';$('#results').append(link)
}
$('#compare').onclick=function(){if(!selected)return;const orig=preview.src===selected.out;preview.src=orig?selected.original:selected.out;this.textContent=orig?'查看作品':'查看原图'}
function gallery(){
 const req=db.transaction('art').objectStore('art').getAll()
 req.onsuccess=()=>{
 const entries=req.result.reverse();$('#count').textContent=entries.length+' 件作品';$('#gallery').replaceChildren()
 for(const o of entries){
 const f=document.createElement('figure'),img=new Image(),del=document.createElement('button')
 img.src=o.out;img.alt=names[o.mode];img.onclick=()=>{show(o);$('#view').scrollIntoView({block:'center'})}
 del.textContent='删除';del.onclick=()=>{if(confirm('删除这件本机作品？'))db.transaction('art','readwrite').objectStore('art').delete(o.id).onsuccess=gallery}
 f.append(img,del,names[o.mode]+' · '+o.strength+'%');$('#gallery').append(f)
 }
 }}
try{const open=indexedDB.open('diese-local',1);open.onupgradeneeded=()=>open.result.createObjectStore('art',{keyPath:'id',autoIncrement:true});open.onsuccess=()=>{db=open.result;gallery()}}catch{}
function tensor(img){
 const canvas=document.createElement('canvas');canvas.width=canvas.height=256
 const c=canvas.getContext('2d'),w=img.naturalWidth,h=img.naturalHeight,n=Math.min(w,h)
 c.fillStyle='white';c.fillRect(0,0,256,256);c.drawImage(img,(w-n)/2,(h-n)/2,n,n,0,0,256,256)
 const pixels=c.getImageData(0,0,256,256),data=new Float32Array(196608)
 for(let i=0;i<65536;i++)for(let k=0;k<3;k++)data[i+65536*k]=pixels.data[4*i+k]/255
 return {x:new ort.Tensor('float32',data,[1,3,256,256]),canvas,c,pixels}
}
$('#run').onclick=async function(){
 this.disabled=true;dirty=true
 try{
 ort.env.wasm.numThreads=1
 await Promise.all([source.decode(),style.decode()])
 const a=tensor(source),b=tensor(style),strength=+$('#power').value,original=a.canvas.toDataURL(),group=[]
 for(const mode of $('#model').value==='dual'?['microast','adain']:[$('#model').value]){
 hint.textContent='正在加载 '+names[mode]+' 模型，首次约 '+(mode==='adain'?'42':'2')+' MB…'
 if(last!==mode){if(session)await session.release();last=null;session=null;session=await ort.InferenceSession.create('models/'+mode+'.onnx',{executionProviders:['wasm']});last=mode}
 hint.textContent=names[mode]+' 正在本机生成…';await new Promise(r=>setTimeout(r,40))
 const y=(await session.run({original:a.x,style:b.x})).painted.data
 for(let i=0;i<65536;i++)for(let k=0;k<3;k++){const j=i+65536*k;a.pixels.data[i*4+k]=255*(a.x.data[j]+(y[j]-a.x.data[j])*strength/100)}
 a.c.putImageData(a.pixels,0,0)
 const item={out:a.canvas.toDataURL(),original,mode,strength}
 if(db){const tx=db.transaction('art','readwrite');tx.objectStore('art').add(item);tx.oncomplete=gallery;tx.onabort=()=>hint.textContent='本机保存失败，请下载作品。'}
 item.group=group;group.push(item);show(item)
 }
 hint.textContent=db?'生成完成 · 已保存至本机作品库':'生成完成 · 请下载作品'
 if(innerWidth<760)$('#view').scrollIntoView({block:'center'})
 }catch(e){console.error(e);hint.textContent='生成失败，请检查网络并使用新版浏览器重试。'}finally{this.disabled=false}
}
