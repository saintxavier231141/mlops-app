const byId = id => document.getElementById(id)
const fields = [
  ["sales","sales_7","За 7 дней",12],
  ["sales","sales_28","За 28 дней",56],
  ["sales","previous_28","Предыдущие 28",61],
  ["sales","sales_84","За 84 дня",183],
  ["sales","active_days_28","Дней с продажами",23,28],
  ["sales","year_ago_28","Год назад за 28",48],
  ["prices","price","Текущая",2.5],
  ["prices","previous_price","4 недели назад",2.45],
  ["calendar","month","Месяц начала",5,12],
  ["calendar","event_days","Дней с событиями",3,28],
  ["calendar","snap_days","Дней SNAP",10,28]
]
const historyBox = byId("history")
const question = byId("question")
let context = {}
let busy = false

function node(tag,parent,text="",cls="") {
  const el=document.createElement(tag)
  el.textContent=text
  el.className=cls
  parent.append(el)
  return el
}

for (const [section,key,title,value,max] of fields) {
  const label=node("label",byId(section),title)
  const input=node("input",label)
  Object.assign(input,{type:"number",name:key,defaultValue:String(value),required:true,
    min:key==="month"?1:0,max:max||100000000,step:section==="prices"?0.01:1})
}

function clearChat() {
  context={}
  historyBox.querySelectorAll(".message").forEach(el=>el.remove())
  byId("welcome").hidden=false
  byId("state").textContent=""
  question.value=""
}
byId("restart").onclick=clearChat
byId("reset").onclick=()=>{byId("inputs").reset();clearChat()}
byId("inputs").oninput=()=>{
  context={}
  byId("state").textContent="Данные изменились. Следующий расчёт начнётся с исходной цены."
}
byId("inputs").onsubmit=e=>e.preventDefault()
const number=v=>v==null?"—":v.toLocaleString("ru-RU",{maximumFractionDigits:2})

function resultTable(box,rows) {
  const metrics=rows[0].units===undefined
  const headers=metrics?["Модель","WAPE, проверка","WAPE, тест"]:["Модель","Цена","Спрос, шт.","Выручка"]
  const table=node("table",node("div",box,"","scroll"))
  const title=node("tr",table)
  headers.forEach(h=>node("th",title,h))
  for (const r of rows) {
    const row=node("tr",table)
    node("td",row,r.model+" v"+r.version)
    const cells=metrics?[r.cv_wape,r.test_wape]:[r.price,r.units,r.revenue]
    cells.forEach(n=>node("td",row,number(n)+(metrics && n!=null?"%":"")))
  }
}
const actions={forecast:"Прогноз",price:"Сценарий цены",stock:"Проверка запаса",
  compare:"Сравнение моделей",quality:"Метрики MLflow",explain:"Справка"}

async function send() {
  if(busy || !question.value.trim()) return
  const form=byId("inputs")
  if(!form.checkValidity()) {byId("data").open=true;form.reportValidity();return}
  const inputs=Object.fromEntries([...new FormData(form)].map(([k,v])=>[k,Number(v)]))
  const text=question.value.trim()
  busy=true
  byId("welcome").hidden=true
  node("div",historyBox,text,"message user")
  const reply=node("div",historyBox,"Обрабатываю вопрос…","message")
  historyBox.scrollTop=historyBox.scrollHeight
  const controls=document.querySelectorAll("input,button,textarea")
  controls.forEach(el=>el.disabled=true)
  try {
    const response=await fetch("/api/v1/chat",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({question:text,inputs,...context})})
    const data=await response.json()
    if(!response.ok) throw new Error(typeof data.detail==="string"?data.detail:
      "Проверьте продажи за 7, 28 и 84 дня и число дней с продажами.")
    reply.textContent=""
    node("div",reply,actions[data.action],"label")
    node("div",reply,data.answer)
    if(data.rows?.length) resultTable(reply,data.rows)
    context.previous=data.action
    if(data.price!=null) {
      Object.assign(context,{price:data.price,stock:data.stock,target:data.target})
      byId("state").textContent="Цена "+number(data.price)+"  ·  "+data.target+
        (data.stock==null?"":"  ·  Остаток "+number(data.stock)+" шт.")
    }
    question.value=""
  } catch(error) {
    reply.classList.add("error")
    reply.textContent=error instanceof SyntaxError || error instanceof TypeError ?
      "Нет связи с приложением. Повторите запрос." : error.message
  } finally {
    busy=false
    controls.forEach(el=>el.disabled=false)
    historyBox.scrollTop=historyBox.scrollHeight
    question.focus({preventScroll:true})
  }
}
byId("ask").onsubmit=e=>{e.preventDefault();send()}
question.onkeydown=e=>{
  if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();send()}
}
for (const btn of byId("ideas").children) btn.onclick=()=>{question.value=btn.textContent;send()}
if(window.matchMedia("(max-width:820px)").matches) byId("data").open=false
