let assets,py
function read(name){
 if(!assets[name])throw Error('Missing local file '+name)
 const str=atob(assets[name]),buf=new Uint8Array(str.length)
 for(let i=0;i<str.length;i++)buf[i]=str.charCodeAt(i)
 return buf
}
self.fetch=async input=>{
 const name=(input.url||String(input)).split('/').pop()
 return new Response(read(name),{headers:{'Content-Type':name.endsWith('wasm')?'application/wasm':name.endsWith('.json')?'application/json':'application/octet-stream'}})
}
async function init(all){
 assets=all
 for(const f of ['pyodide.js','pyodide.asm.js']){
 const u=URL.createObjectURL(new Blob([read(f)],{type:'text/javascript'}))
 importScripts(u);URL.revokeObjectURL(u)
 }
 py=await loadPyodide({indexURL:'https://offline.invalid/',packages:['numpy','scipy']})
 py.unpackArchive(read('thermal.zip'),'zip')
 assets=null
 py.runPython(`
import json
from engine import run
import wasm_support
from intake import archive,parts
def dispatch(path,raw):
    if path=='archive':
        value=archive(bytes(raw.to_py()))
    else:
        d=json.loads(raw)
        value=parts(d) if path=='parts' else run(d,path=='preview')
    return json.dumps(value,ensure_ascii=False,allow_nan=False)
`)
}
let boot,queue=Promise.resolve()
onmessage=({data})=>{
 if(data.assets){boot=init(data.assets);boot.then(()=>postMessage({ready:true}),e=>postMessage({fatal:String(e)}));return}
 queue=queue.then(async()=>{
 const {id,path,raw}=data
 try{
 await boot
 py.globals.set('_arg',raw);py.globals.set('_path',path)
 const result=py.runPython('dispatch(_path,_arg)')
 postMessage({id,result})
 }catch(e){postMessage({id,error:String(e)})}
 finally{if(py&&py.globals.has('_arg'))py.globals.delete('_arg')}
 })
}
