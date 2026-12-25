let w,seq=0,fail='',waiting=new Map()
function engineFail(reason){
 fail=reason;document.getElementById('offline').textContent='引擎停止'
 for(let {reject} of waiting.values())reject(Error(reason))
 waiting.clear()
}
function bootOffline(){
 const script=document.getElementById('workerCode').textContent
 const url=URL.createObjectURL(new Blob([script],{type:'text/javascript'}))
 w=new Worker(url);URL.revokeObjectURL(url)
 w.onerror=e=>engineFail(e.message||'浏览器无法加载本地引擎，请用桌面版 Chrome 或 Edge 打开完整 HTML')
 w.onmessage=({data})=>{
 if(data.fatal)return engineFail(data.fatal)
 if(data.ready){document.getElementById('offline').textContent='离线引擎已就绪';return}
 const task=waiting.get(data.id);if(!task)return
 waiting.delete(data.id)
 if(data.error)task.reject(Error(data.error.split('\n').filter(Boolean).at(-1)))
 else task.resolve({ok:true,json:async()=>JSON.parse(data.result)})
 }
 const el=document.getElementById('bundle')
 w.postMessage({assets:JSON.parse(el.textContent)})
}
async function localRequest(path,o){
 if(fail)throw Error(fail)
 const raw=path==='/archive'?new Uint8Array(await o.body.arrayBuffer()):o.body
 return new Promise((resolve,reject)=>{
 const id=++seq;waiting.set(id,{resolve,reject})
 w.postMessage({id,path:path.slice(1),raw})
 })
}
document.getElementById('cancelWork').onclick=()=>{
 w.terminate();engineFail('计算已取消，保留当前工程。');fail=''
 document.getElementById('offline').textContent='重启中…';bootOffline()
}
bootOffline()
