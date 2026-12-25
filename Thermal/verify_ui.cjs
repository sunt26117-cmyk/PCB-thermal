const url=process.argv[2],htmlFetch=fetch
global.fetch=(u,o)=>htmlFetch(new URL(u,url),o)
global.window={}
const els={}
class El{
 constructor(){this.style={};this.clientWidth=700;this.value=''}
 set value(x){this._v=String(x)}get value(){return this._v}
 replaceChildren(...a){if(a.length)this.value=a[0].value}
 getContext(){return new Proxy({},{get:()=>()=>{}})}
 add(){} append(){} insertRow(){return this} insertCell(){return this}
 insertAdjacentHTML(){}
}
global.Option=class{constructor(n,val){this.value=val}}
global.document={createElement:()=>new El(),getElementById:k=>els[k]??=new El()}
fetch('/').then(a=>a.text()).then(html=>{
let js=html.split('<script>')[1].split('</script>')[0]
global.confirm=()=>true
eval(js+`
;(async()=>{
const fs=require('fs'),assert=require('node:assert/strict')
async function ready(){while($('solve').disabled)await new Promise(resolve=>setTimeout(resolve,20));assert.ok(b,$('warning').textContent)}
await ready()
$('metric').value='D';$('where').value='left';$('strip').value=.5;$('gapmm').value=.25;$('direction').value='out'
$('overlay').checked=true
await importZip(fs.readFileSync('sample/BLDC.zip'));await ready()
$('selectQ').onclick();$('addBatch').onclick()
assert.equal(rows('probes',6)[0][2],9)
$('undo').onclick();assert.equal(v('sources'),'')
$('direction').value='in';$('gapmm').value=0
choices.forEach(a=>a.checked=true);$('addBatch').onclick()
assert.equal(rows('probes',6)[0][2],9.75)
$('heat').value=3;$('cool').value=1;$('cell').value=2
let base=config()
base.sources.forEach((s,j)=>s[6]=.2*(j+1))
base.focus=2;load(JSON.parse(JSON.stringify(base)));await ready()
await run(false)
assert.ok(r,$('warning').textContent)
let captures={}
download=(name,body)=>captures[name]=body
assert.equal(shortRows.length,50)
let zgrid=timeMatrix()
assert.equal(zgrid.length,8)
assert.equal(zgrid[0].length,8)
assert.ok(Math.abs(zgrid[2][1]-shortRows[2].at(-1))<1e-10)
let testProfile=driveCase('Time_s,Q1,Q2'+String.fromCharCode(10)+'0,1,0'+String.fromCharCode(10)+'3,0,0',d,r)
assert.equal(testProfile.csv.length,r.t.indexOf(3)+2)
testProfile.csv.slice(1).forEach((row,i)=>assert.ok(Math.abs(row[3]-r.z[i][0][1])<1e-10))
let delayed=driveCase(['Time_s,Q1,Q2','0,1,0','1,0,2','3,0,0'].join(String.fromCharCode(10)),d,r)
let endRow=delayed.csv.at(-1)
assert.ok(Math.abs(endRow[1]-(r.z[r.t.indexOf(3)][0][0]-shortRows[1].at(-1)+2*shortRows[8].at(-1)))<1e-9)
assert.throws(()=>driveCase(['Time_s,Q1','0,1','4,0'].join(String.fromCharCode(10)),d,r))
console.log('Profile superposition, delay, matrix orientation passed')
assert.ok(r.reduction)
await $('reference').onclick()
assert.equal(shortRows[0].at(-1),'稳态差 K')
$('earlyCSV').onclick()
assert.ok(captures['Early_K.csv'])
csv(true);$('mix').onclick();$('matrixcsv').onclick()
assert.equal(captures['All_rise.csv'].split('\\n')[0].split(',').length,50)
assert.equal(captures['Steady_K_per_W.csv'].split('\\n').length,8)
let mixed=captures['Load_contributions.csv'].split('\\n').slice(1).map(x=>x.split(','))
let loadResult=await post('solve',{...base,mode:'load'})
$('casezero').onclick();$('casecsv').onclick()
assert.equal(+captures['Load_time.csv'].trim().split('\\n').at(-1).split(',')[1],0)
$('casereset').onclick();$('casecsv').onclick()
assert.equal(captures['Load_time.csv'].split('\\n')[0].split(',').length,15)
let peak=0
for(let i=0;i<mixed.length;i++)peak=Math.max(peak,Math.abs(+mixed[i].at(-2)-loadResult.z[Math.floor(i/7)][0][i%7]))
assert.ok(peak<1e-9)
$('pct').value=5;$('absolute').value=.05;$('finer').value=1
await $('checkmesh').onclick()
assert.equal(comparison?.length,50,$('checkinfo').textContent)
assert.ok(comparison.slice(1).every(line=>Number.isFinite(line[11])&&line[12]===2))
$('checkcsv').onclick()
assert.equal(captures['Mesh_check.csv'].split('\\n').length,50)
console.log('CSV / edge / mesh passed. Max error K',peak)
$('finecsv').onclick()
assert.ok(captures['Fine_1mm.csv'])
await $('tmcheck').onclick()
assert.ok($('tmstatus').textContent.includes('最大差'),$('tmstatus').textContent)
$('clear').onclick();$('where').value='all'
global.prompt=(title,n)=>n
box('boxH',[3,4],[7,6]);assert.equal(rows('sources',7)[0][0],'Q1')
$('rc').value='Q1,0.8,0.02,1.2,0.1'
transform('clone',[15,12],'H0')
assert.ok(packages().Q2)
transform('rotate',[],'H1');assert.equal(rows('sources',7)[1][4],2)
transform('move',[1,2],'H1');assert.equal(rows('probes',6)[1][2],16)
$('back').onclick();assert.equal(rows('probes',6)[1][2],15)
$('forward').onclick();assert.equal(rows('probes',6)[1][2],16)
$('timT').value=.8;$('timK').value=3;$('timR').value=0
box('boxP',[2,3],[8,9]);assert.equal(rows('pads',6)[0][5],3750)
box('boxT',[1,1],[2,2]);assert.equal(rows('probes',6).length,3)
setEnv({mode:'metal'});$('copperOnly').checked=true
let updated=config();load(updated);await ready()
await $('auditRun').onclick();assert.equal($('prebox').hidden,false);assert.equal(v('envmode'),'metal');assert.equal(config().packages.Q2.length,2)
await run(false);assert.ok(r,$('warning').textContent)
assert.equal(r.aux_names.length,5);$('auxcsv').onclick();assert.ok(captures['Q1_nodes.csv'])
console.log('Editor / auxiliary nodes / fine export / time refinement passed')
let report=compareData(['Time_s,Q1','0,25','0.5,26','3,28'].join(String.fromCharCode(10)),{sources:[['Q1']],mode:'unit',ambient:25,probes:[['Q1']]},{t:[0,1],z:[[[0]],[[1]]]},0,true,2)
assert.equal(report.summary[1][3],0);assert.equal(report.ignored,1)
console.log('Measurement comparison passed')
})()`)
})
