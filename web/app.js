const $=(s,r=document)=>r.querySelector(s);
const ESC={"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>ESC[c]);
const store={get(k,d){try{const v=localStorage.getItem("mofu."+k);return v===null?d:JSON.parse(v)}catch{return d}},set(k,v){try{localStorage.setItem("mofu."+k,JSON.stringify(v))}catch{}}};
const fx=(v,d=1)=>v==null||!isFinite(v)||v<=0?"—":Number(v).toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const fint=v=>v==null||!isFinite(v)?"—":Math.round(v).toLocaleString("en-US");
function kvHit(t){
  const n=t.prompt_reused_tokens;
  if(!(n>0))return "";
  const reused=n>=1024?(n/1024).toFixed(1)+"K":fint(n);
  return `<span class="pill">KV hit ${reused} (+${fint(t.prompt_prefilled_tokens)} new)</span>`;
}
const GiB=1073741824;
const fb=b=>{if(!b)return"0";const g=b/GiB;return g>=100?g.toFixed(0)+" GiB":g>=1?g.toFixed(g>=10?1:2)+" GiB":(b/1048576).toFixed(0)+" MiB"};
const fdur=s=>{s=Math.floor(s||0);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?h+"h "+m+"m":m?m+"m "+(s%60)+"s":s+"s"};
let apiKey=store.get("apiKey",""),authOn=false,status=null,paused=false,generating=false,controller=null,offline=false;
// Request lifecycle: idle → loading (request sent, no response yet) → prefill (stream open, no text yet)
// → gen (text streaming) → idle, or → cancel / error (shown briefly, then idle).
let phase="idle",phaseAt=0,phaseTimer=0,blocked="",lastTurn=null;
function hdr(json){const h={};if(json)h["Content-Type"]="application/json";if(apiKey)h.Authorization="Bearer "+apiKey;return h}
function toast(t){const e=$("#toast");e.textContent=t;e.classList.add("on");clearTimeout(toast.t);toast.t=setTimeout(()=>e.classList.remove("on"),1600)}
async function copyText(t){try{await navigator.clipboard.writeText(t)}catch{const a=document.createElement("textarea");a.value=t;a.style.position="fixed";a.style.opacity="0";document.body.appendChild(a);a.select();try{document.execCommand("copy")}catch{}a.remove()}toast("Copied")}

/* ---------- theme & mascot ---------- */
const themeNow=()=>store.get("theme","")||(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light");
function paintTheme(){const t=themeNow();document.documentElement.dataset.theme=t;$("#themeBtn").textContent=t==="dark"?"Light theme":"Dark theme"}
$("#themeBtn").onclick=()=>{store.set("theme",themeNow()==="dark"?"light":"dark");paintTheme()};
matchMedia("(prefers-color-scheme:dark)").addEventListener("change",paintTheme);
paintTheme();
document.querySelectorAll("[data-art]").forEach(i=>i.src=ART[i.dataset.art]);
// The mascot shows what the engine is doing: reading the prompt, typing the answer, asleep when unreachable.
const POSE={ready:"hello",load:"read",prefill:"read",gen:"type",busy:"type",cancel:"hello",err:"sleep",off:"sleep",rest:"sleep",lock:"sleep"};
function paintPose(cls){const p=POSE[cls]||"hello",i=$("#pose");if(i.dataset.p!==p){i.dataset.p=p;i.src=ART[p]}}
// The empty chat already shows a large mascot, so the small one steps aside there.
function paintGreeting(){document.body.classList.toggle("greeting",!msgs.length&&!$("#view-chat").hidden)}

/* ---------- views ---------- */
function show(view){
  if(!["chat","dashboard","api"].includes(view))view="chat";
  document.querySelectorAll(".tab").forEach(t=>t.setAttribute("aria-selected",String(t.dataset.view===view)));
  for(const v of ["chat","dashboard","api"])$("#view-"+v).hidden=v!==view;
  if(location.hash!=="#"+view)history.replaceState(null,"","#"+view);
  if(view==="dashboard"&&status)renderDash();
  if(view==="api")renderApi();
  if(view==="chat")$("#input").focus();
  paintGreeting();
}
document.querySelectorAll(".tab").forEach(t=>t.onclick=()=>show(t.dataset.view));
window.addEventListener("hashchange",()=>show(location.hash.slice(1)));

/* ---------- connection & key ---------- */
function setConn(){
  const c=$("#conn"),t=$("#connText");
  let cls="ready",txt="Idle",tip="Ready for a new request";
  const queued=status&&status.metrics.pending_requests>0;
  const state=status&&status.model.state;
  if(phase==="loading"&&state==="loading"){cls="load";txt="Loading model";tip="The model was unloaded; it is being loaded again"}
  else if(phase==="loading"){cls="load";txt=queued?"Queued":"Loading";tip="Request sent, waiting for the server"}
  else if(phase==="prefill"){cls="prefill";txt="Prefilling";tip="Reading the prompt; the first token follows"}
  else if(phase==="gen"){cls="gen";txt="Generating";tip="Streaming the answer"}
  else if(phase==="cancel"){cls="cancel";txt="Cancelled";tip="The last request was stopped"}
  else if(phase==="error"){cls="err";txt="Error";tip="The last request failed; see the message in the chat"}
  else if(offline){cls="off";txt="Offline";tip="Cannot reach mofu serve"}
  else if(blocked){cls="err";txt="Blocked";tip=blocked}
  else if(authOn&&!status){cls="lock";txt="Key required";tip="Set the API key"}
  else if(!status){cls="load";txt="Connecting";tip="Waiting for /api/status"}
  else if(state==="loading"){cls="load";txt="Loading model";tip="The model is being loaded again"}
  else if(state==="unloaded"){cls="rest";txt="Unloaded";tip="The model left the memory while idle. The next message loads it again"}
  else if(status.metrics.busy){cls="busy";txt="Busy";tip="Another client is generating"}
  c.className="conn "+cls;t.textContent=txt;c.title=tip;paintPose(cls);
}
function setPhase(p){
  phase=p;phaseAt=performance.now();clearTimeout(phaseTimer);
  if(p==="cancel"||p==="error")phaseTimer=setTimeout(()=>{if(phase===p){phase="idle";setConn()}},p==="error"?6000:3000);
  setConn();paintPhase();
}
function phaseLine(){
  const s=((performance.now()-phaseAt)/1000).toFixed(1)+" s";
  const q=status&&status.metrics.pending_requests>0;
  const txt=phase==="loading"&&status&&status.model.state==="loading"?"Loading the model again · "+s:phase==="loading"?(q?"Queued behind another request":"Sending request")+" · "+s:phase==="prefill"?"Prefilling prompt · "+s:"Starting";
  return `<p class="phase${phase==="gen"?" gen":""}"><span class="spin" aria-hidden="true"></span>${esc(txt)}</p>`;
}
function paintPhase(){
  const i=msgs.length-1,m=msgs[i];if(!m||!m.streaming||m.content)return;
  const b=$("#b"+i);if(b)b.innerHTML=phaseLine();
  $("#live").textContent=phase==="prefill"?"prefilling":phase==="loading"?"loading":"";
}
function openKey(){const d=$("#keyDlg");$("#keyIn").value=apiKey;if(!d.open)d.showModal();$("#keyIn").focus()}
$("#keyBtn").onclick=openKey;
$("#keyCancel").onclick=()=>$("#keyDlg").close();
$("#keySave").onclick=()=>{apiKey=$("#keyIn").value.trim();store.set("apiKey",apiKey);$("#keyDlg").close();poll()};
$("#keyClear").onclick=()=>{apiKey="";store.set("apiKey","");$("#keyIn").value="";$("#keyDlg").close();poll()};
$("#keyIn").addEventListener("keydown",e=>{if(e.key==="Enter"){e.preventDefault();$("#keySave").click()}});

/* ---------- status polling ---------- */
let inflight=false;
async function poll(){
  if(inflight)return;inflight=true;
  try{
    const r=await fetch("/api/status",{headers:hdr(),cache:"no-store"});
    offline=false;
    if(r.status===401){authOn=true;$("#keyBtn").hidden=false;status=null;setConn();if(!$("#keyDlg").open&&!poll.asked){poll.asked=true;openKey()}return}
    if(r.status===403){const e=await r.json().catch(()=>null);blocked="HTTP 403 · "+(e&&e.error&&e.error.message||"forbidden");return}
    if(!r.ok)throw new Error("HTTP "+r.status);
    blocked="";status=await r.json();status.at=Date.now();
    renderTop();
    if(!paused&&!$("#view-dashboard").hidden)renderDash();
  }catch(e){offline=true}
  finally{inflight=false;setConn()}
}
async function probeAuth(){
  try{const r=await fetch("/api/status",{cache:"no-store"});if(r.status===401){authOn=true;$("#keyBtn").hidden=false}}catch{}
}
function renderTop(){
  const m=status.model;
  $("#ver").textContent="v"+status.version;
  $("#modelName").textContent=m.name||"—";$("#modelName").title=(m.file||m.name)+(m.family?" · "+m.family:"");
  $("#modePill").textContent=(m.mode==="dual-gpu"?"Two RDNA 4 GPUs":"One RDNA 4 GPU");
  $("#specPill").hidden=!m.speculative_active;
  $("#specPill").title=m.draft_model?"Draft: "+m.draft_model:"";
  paintAttach();
  const g=status.hardware.gpus,used=g.filter(x=>m.gpu_ids.includes(x.hip_ordinal));
  const list=used.length?used:g;
  if(list.length){let u=0,t=0;for(const x of list){u+=x.vram_total-x.vram_free;t+=x.vram_total}$("#sVram").textContent=(u/GiB).toFixed(1)+"/"+(t/GiB).toFixed(0)+" GiB"}
  else $("#sVram").textContent="—";
  $("#sTg").textContent=status.metrics.last_tg_tok_s>0?fx(status.metrics.last_tg_tok_s)+" tok/s":"—";
  $("#sTtft").textContent=status.metrics.last_ttft_ms>0?fint(status.metrics.last_ttft_ms)+" ms":"—";
  updateSpecNote();paintModelSettings();paintContext();
}
function loop(){setTimeout(async()=>{await poll();loop()},1500)}
/* ---------- dashboard ---------- */
$("#pauseBtn").onclick=()=>{paused=!paused;$("#pauseBtn").textContent=paused?"Resume":"Pause";if(!paused&&status)renderDash()};
function level(p){return p>=.95?"c":p>=.85?"w":""}
function meter(label,used,total,known=true,extra=""){
  if(!known||!total)return `<div class="meter"><div class="mrow"><span>${esc(label)}</span><span class="num">not reported</span></div><div class="track"></div></div>`;
  const p=Math.max(0,Math.min(1,used/total)),l=level(p);
  const tag=l==="c"?'<span class="lvl c">Critical</span>':l==="w"?'<span class="lvl w">High</span>':"";
  return `<div class="meter"><div class="mrow"><span>${esc(label)} ${tag}</span><span class="num">${fb(used)} / ${fb(total)} · ${(p*100).toFixed(0)}%${extra}</span></div><div class="track"><div class="fill ${l}" style="width:${(p*100).toFixed(1)}%"></div></div></div>`;
}
function renderDash(){
  if(!status)return;
  const s=status,m=s.model,k=s.metrics;
  $("#updated").textContent="updated "+new Date(s.at).toLocaleTimeString()+(paused?" · paused":"");
  $("#uptime").textContent="uptime "+fdur(k.uptime_seconds)+" · "+fint(k.total_requests)+" requests · "+fint(k.pending_requests)+" queued";
  const unit=(v,u)=>v+"<small>"+u+"</small>",last=s.history[s.history.length-1];
  $("#kTg").innerHTML=k.last_tg_tok_s>0?unit(fx(k.last_tg_tok_s),"tok/s"):"—";
  $("#kPp").innerHTML=k.last_pp_tok_s>0?unit(fx(k.last_pp_tok_s,0),"tok/s"):"—";
  $("#kTtft").innerHTML=k.last_ttft_ms>0?unit(fint(k.last_ttft_ms),"ms"+(last?" for "+fint(last.prompt_tokens)+" tokens":"")):"—";
  $("#k4h").textContent=m.speculative_active?"Draft tokens accepted":"Generated in total";
  $("#k4").innerHTML=!m.speculative_active?unit(fint(k.total_generated_tokens),"tokens"):k.last_acceptance_rate>0?unit((k.last_acceptance_rate*100).toFixed(0)+"%",fx(k.last_tokens_per_verify,2)+" per check"):"—";
  const gp=s.hardware.gpus;
  $("#gpus").innerHTML=gp.length?gp.map(g=>{
    const idx=m.gpu_ids.indexOf(g.hip_ordinal);
    const role=idx===0?'<span class="pill warm">Primary</span>':idx===1?'<span class="pill">Secondary</span>':'<span class="pill">Not used</span>';
    return `<div class="card"><div class="ghead"><span class="gname">${esc(g.name||"GPU")}</span><span class="pill">${esc(g.arch)}</span>${role}${g.drives_display?'<span class="pill">Display</span>':""}<span class="grow"></span><span class="sub mono">HIP ${g.hip_ordinal}</span></div>`+
      meter("Dedicated VRAM",g.vram_total-g.vram_free,g.vram_total)+
      meter("WDDM local budget",g.wddm_usage,g.wddm_budget,g.wddm_known)+
      meter("WDDM non-local (pinned host)",g.wddm_nonlocal_usage,g.wddm_nonlocal_budget,g.wddm_nonlocal_known)+"</div>";
  }).join(""):`<div class="card"><div class="nodata">${s.hardware.known?"No RDNA 4 GPU reported by HIP.":s.model.state&&s.model.state!=="ready"?"The model is unloaded, so its memory is free. The figures return with the next request.":"Hardware telemetry is not available on this server."}</div></div>`;
  const h=s.hardware.host;
  $("#host").innerHTML=`<dl class="kv"><dt>CPU ISA</dt><dd>${esc(m.cpu_isa||"—")}</dd><dt>Worker threads</dt><dd>${fint(m.threads)}${h.logical_threads?" of "+fint(h.logical_threads)+" logical":""}</dd></dl>`+
    meter("System RAM in use",h.ram_total-h.ram_available,h.ram_total,!!h.ram_total," · "+fb(h.ram_available)+" free")+
    meter("Commit charge",h.commit_limit-h.commit_available,h.commit_limit,!!h.commit_limit," · "+fb(h.commit_available)+" available");
  const rat=(m.rationale||[]).length?`<details><summary>Planner rationale (${m.rationale.length})</summary><ul>${m.rationale.map(r=>"<li>"+esc(r)+"</li>").join("")}</ul></details>`:"";
  $("#placement").innerHTML=`<dl class="kv"><dt>Model</dt><dd>${esc(m.file||m.name)}</dd>${m.file&&m.file!==m.name?`<dt>Name in the API</dt><dd>${esc(m.name)}</dd>`:""}<dt>Family</dt><dd>${esc(m.family||"—")}</dd><dt>Mode</dt><dd>${esc(m.mode)} · GPU ${m.gpu_ids.map(esc).join(" + ")||"—"}</dd><dt>Context</dt><dd>${fint(m.context)} tokens</dd><dt>Prefill batch</dt><dd>${fint(m.max_batch)}</dd><dt>Vocabulary</dt><dd>${fint(m.vocab_size)}</dd><dt>Draft</dt><dd>${m.speculative_active?esc(m.draft_model||"active"):"none"}</dd><dt>Images</dt><dd>${m.vision_model?esc(m.vision_model):"off"}</dd>${m.state?`<dt>In memory</dt><dd>${m.state==="unloaded"?"no, unloaded while idle":m.state==="loading"?"loading":"yes"}</dd>`:""}</dl>`+rat;
  chart("#chTg",s.history,"tg_tok_s","Generation speed",1,720,230);
  chart("#chPp",s.history,"pp_tok_s","Prompt reading speed",0,560,190);
  table(s.history);
}
function niceStep(v){if(v<=0)return 1;const e=Math.pow(10,Math.floor(Math.log10(v))),f=v/e;return (f<=1?1:f<=2?2:f<=2.5?2.5:f<=5?5:10)*e}
function chart(sel,hist,key,name,dec,W,H){
  const el=$(sel);
  if(!hist.length){el.innerHTML='<div class="nodata">No requests yet. Send a chat message to see its speed here.</div>';return}
  W=Math.max(280,el.clientWidth||W);H=Math.min(H,Math.round(W*.55)); // Draw at real size so the labels stay readable.
  const L=44,R=8,T=16,B=22,n=20,iw=W-L-R,ih=H-T-B,slot=iw/n,bw=Math.min(24,Math.max(4,slot-2));
  const vals=hist.map(x=>x[key]||0),top=Math.max(...vals)*1.05,step=niceStep(top/4),ticks=Math.max(1,Math.ceil(top/step)),max=step*ticks;
  let g="";
  for(let i=0;i<=ticks;i++){const y=T+ih-ih*i/ticks,v=step*i;g+=`<line class="gl" x1="${L}" x2="${W-R}" y1="${y}" y2="${y}"/><text class="ax" x="${L-6}" y="${y+3}" text-anchor="end">${v>=1000?+(v/1000).toFixed(1)+"k":v.toFixed(v<10&&v%1?1:0)}</text>`}
  const off=n-hist.length;
  hist.forEach((t,i)=>{
    const v=vals[i],h=v>0?Math.max(2,ih*v/max):0,x=L+(off+i)*slot+(slot-bw)/2,y=T+ih-h,r=Math.min(4,bw/2,h);
    const d=h>0?`M${x},${T+ih}V${y+r}Q${x},${y} ${x+r},${y}H${x+bw-r}Q${x+bw},${y} ${x+bw},${y+r}V${T+ih}Z`:"";
    g+=`<rect class="hit" data-i="${i}" x="${L+(off+i)*slot}" y="${T}" width="${slot}" height="${ih}"/><path class="mk" d="${d}" fill="var(--mark)"/>`;
  });
  const lv=vals[vals.length-1];
  if(lv>0&&bw>=20){const lx=L+(n-.5)*slot,ly=T+ih-Math.max(2,ih*lv/max)-5;g+=`<text class="lab" x="${lx}" y="${Math.max(ly,11)}" text-anchor="middle">${fx(lv,dec)}</text>`}
  g+=`<line class="base" x1="${L}" x2="${W-R}" y1="${T+ih}" y2="${T+ih}"/><text class="ax" x="${L}" y="${H-6}">older</text><text class="ax" x="${W-R}" y="${H-6}" text-anchor="end">latest</text>`;
  el.innerHTML=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${name} over recent requests">${g}</svg>`;
  el.querySelectorAll(".hit").forEach(h=>{
    h.onmousemove=e=>tipShow(e,hist[+h.dataset.i]);
    h.onmouseleave=tipHide;
  });
}
function tipShow(e,t){
  const tip=$("#tip");
  tip.innerHTML=`<div class="sub">${new Date(t.timestamp_ms).toLocaleTimeString()} · ${esc(t.stop_reason)}</div>`+
    `<div>Answer <b>${fx(t.tg_tok_s)}</b> tok/s</div><div>Prompt <b>${fx(t.pp_tok_s,0)}</b> tok/s</div><div>First token <b>${fint(t.ttft_ms)}</b> ms</div>`+
    `<div>Tokens <b>${fint(t.prompt_tokens)}</b> → <b>${fint(t.generated_tokens)}</b></div>`+(t.speculative?`<div>Accept <b>${(t.acceptance_rate*100).toFixed(0)}%</b> · <b>${fx(t.tokens_per_verify,2)}</b>/verify</div>`:"");
  tip.hidden=false;
  const x=Math.min(e.clientX+14,innerWidth-tip.offsetWidth-8),y=Math.min(e.clientY+14,innerHeight-tip.offsetHeight-8);
  tip.style.left=x+"px";tip.style.top=y+"px";
}
function tipHide(){$("#tip").hidden=true}
function table(hist){
  if(!hist.length){$("#hist").innerHTML='<div class="nodata">No requests yet.</div>';return}
  const rows=hist.slice().reverse().map(t=>`<tr><td>${new Date(t.timestamp_ms).toLocaleTimeString()}</td><td>${fint(t.prompt_tokens)}</td><td>${kvHit(t)}</td><td>${fint(t.generated_tokens)}</td><td>${fint(t.ttft_ms)}</td><td>${fx(t.pp_tok_s,0)}</td><td>${fx(t.tg_tok_s)}</td><td>${t.speculative?(t.acceptance_rate*100).toFixed(0)+"%":"—"}</td><td>${esc(t.stop_reason)}</td></tr>`).join("");
  $("#hist").innerHTML=`<div style="overflow:auto"><table><thead><tr><th>Time</th><th>Prompt</th><th>KV cache</th><th>Generated</th><th>First token ms</th><th>Prompt tok/s</th><th>Answer tok/s</th><th>Draft accepted</th><th>Stop</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

/* ---------- API tab ---------- */
function renderApi(){
  const o=location.origin,model=status?status.model.name:"model",auth=authOn;
  const EP=[["GET","/health","liveness and model id"],["GET","/v1/models","OpenAI model list"],["POST","/v1/chat/completions","chat, streaming with \"stream\": true"],["POST","/v1/completions","raw text completion"],["GET","/api/status","live hardware, metrics and recent turns (this dashboard)"],...(contexts().length?[["POST","/api/context","load the model again with another context length: {\"context\": 131072}"]]:[])];
  $("#eps").innerHTML=EP.map(([m,p,d])=>`<span class="m${m==="GET"?"":" p"}">${m}</span><div><code>${esc(o+p)}</code><br><span>${esc(d)}</span></div>`).join("");
  const body=JSON.stringify({model,stream:true,messages:[{role:"user",content:"Hello"}]});
  const ah=auth?' `\n  -H "Authorization: Bearer $env:MOFU_API_KEY"':"";
  const S=[
    ["curl.exe · PowerShell 7.3+",`curl.exe -N ${o}/v1/chat/completions \`\n  -H "Content-Type: application/json"${ah} \`\n  -d '${body}'`],
    ["PowerShell · Invoke-RestMethod (also Windows PowerShell 5.1)",`$body = @{\n  model = '${model.replace(/'/g,"''")}'\n  max_tokens = 256\n  messages = @(@{ role = 'user'; content = 'Hello' })\n} | ConvertTo-Json -Depth 4\n$r = Invoke-RestMethod ${o}/v1/chat/completions -Method Post \`\n  -ContentType 'application/json; charset=utf-8'${auth?' `\n  -Headers @{ Authorization = "Bearer $env:MOFU_API_KEY" }':""} \`\n  -Body ([Text.Encoding]::UTF8.GetBytes($body))\n$r.choices[0].message.content\n$r.timings`],
    ["Python · openai SDK (streaming)",`import os\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="${o}/v1", api_key=os.environ.get("MOFU_API_KEY", "none"))\nstream = client.chat.completions.create(\n    model=${JSON.stringify(model)},\n    messages=[{"role": "user", "content": "Hello"}],\n    temperature=0,\n    stream=True,\n)\nfor chunk in stream:\n    if chunk.choices and chunk.choices[0].delta.content:\n        print(chunk.choices[0].delta.content, end="", flush=True)\nprint()`],
    ...(canSee()?[["Python · ask about an image",`import base64\nfrom openai import OpenAI\n\nclient = OpenAI(base_url="${o}/v1", api_key="${auth?"YOUR_KEY":"none"}")\nimage = base64.b64encode(open("photo.jpg", "rb").read()).decode()\nanswer = client.chat.completions.create(\n    model=${JSON.stringify(model)},\n    messages=[{"role": "user", "content": [\n        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},\n        {"type": "text", "text": "What is in this picture?"},\n    ]}],\n)\nprint(answer.choices[0].message.content)`]]:[]),
    ["Live status",`curl.exe ${o}/api/status${auth?' -H "Authorization: Bearer $env:MOFU_API_KEY"':""}`]
  ];
  $("#snips").innerHTML=S.map(([t,c])=>`<div class="code snip"><div class="hd"><span>${esc(t)}</span><button class="btn sm ghost" data-copy>Copy</button></div><pre><code>${esc(c)}</code></pre></div>`).join("");
}
/* ---------- markdown (escape first, then a small block/inline grammar) ---------- */
function inline(s){
  const codes=[];
  s=s.replace(/`([^`\n]+)`/g,(_,c)=>{codes.push(c);return"\u0000"+(codes.length-1)+"\u0000"});
  s=esc(s);
  s=s.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g,(_,t,u)=>`<a href="${u}" target="_blank" rel="noopener noreferrer">${t}</a>`);
  s=s.replace(/\*\*([^*\n]+?)\*\*/g,"<strong>$1</strong>").replace(/__([^_\n]+?)__/g,"<strong>$1</strong>");
  s=s.replace(/(^|[^*\w])\*([^*\n]+?)\*(?!\*)/g,"$1<em>$2</em>").replace(/(^|[^_\w])_([^_\n]+?)_(?![_\w])/g,"$1<em>$2</em>");
  s=s.replace(/~~([^~\n]+)~~/g,"<del>$1</del>");
  return s.replace(/\u0000(\d+)\u0000/g,(_,i)=>"<code>"+esc(codes[+i])+"</code>");
}
function codeBlock(code,lang){
  return `<div class="code"><div class="hd"><span>${esc(lang||"text")}</span><button class="btn sm ghost" data-copy>Copy</button></div><pre><code>${esc(code)}</code></pre></div>`;
}
const RX={fence:/^\s*(`{3,}|~{3,})\s*([\w+#.\-]*)/,h:/^(#{1,6})\s+(.*)$/,hr:/^\s*([-*_])(\s*\1){2,}\s*$/,ul:/^\s*[-*+]\s+(.*)$/,ol:/^\s*\d+[.)]\s+(.*)$/,bq:/^\s*>\s?(.*)$/};
function md(src){
  const L=src.replace(/\r\n?/g,"\n").split("\n"),out=[];let i=0;
  const starts=l=>RX.fence.test(l)||RX.h.test(l)||RX.hr.test(l)||RX.ul.test(l)||RX.ol.test(l)||RX.bq.test(l);
  while(i<L.length){
    const l=L[i];let m;
    if((m=l.match(RX.fence))){const mark=m[1],buf=[];i++;while(i<L.length&&!L[i].trim().startsWith(mark))buf.push(L[i++]);i++;out.push(codeBlock(buf.join("\n"),m[2]));continue}
    if(!l.trim()){i++;continue}
    if((m=l.match(RX.h))){const n=m[1].length;out.push(`<h${n}>${inline(m[2])}</h${n}>`);i++;continue}
    if(RX.hr.test(l)){out.push("<hr>");i++;continue}
    if(RX.bq.test(l)){const buf=[];while(i<L.length&&(m=L[i].match(RX.bq)))buf.push(m[1]),i++;out.push("<blockquote>"+md(buf.join("\n"))+"</blockquote>");continue}
    const ord=RX.ol.test(l);
    if(ord||RX.ul.test(l)){
      const rx=ord?RX.ol:RX.ul,items=[];
      while(i<L.length){
        if((m=L[i].match(rx))){items.push(m[1]);i++}
        else if(L[i].trim()&&/^\s{2,}/.test(L[i])&&items.length&&!RX.fence.test(L[i])){items[items.length-1]+="\n"+L[i].trim();i++}
        else break;
      }
      const tag=ord?"ol":"ul";out.push(`<${tag}>`+items.map(t=>"<li>"+inline(t).replace(/\n/g,"<br>")+"</li>").join("")+`</${tag}>`);continue;
    }
    const buf=[];while(i<L.length&&L[i].trim()&&!(buf.length&&starts(L[i])))buf.push(L[i++]);
    out.push("<p>"+inline(buf.join("\n")).replace(/\n/g,"<br>")+"</p>");
  }
  return out.join("");
}
document.addEventListener("click",e=>{const b=e.target.closest("[data-copy]");if(!b)return;const pre=b.closest(".code").querySelector("pre");copyText(pre.textContent)});
/* ---------- sampling controls ---------- */
const FIELDS=[["temperature","Temperature",0,2,.05],["top_p","Top P",.01,1,.01],["top_k","Top K",0,200,1],["min_p","Min P",0,1,.01],["repeat_penalty","Repeat penalty",.5,2,.01],["max_tokens","Max tokens",0,8192,16]];
const PRESETS={greedy:{temperature:0,top_p:1,top_k:40,min_p:0,repeat_penalty:1},balanced:{temperature:.7,top_p:.9,top_k:40,min_p:.05,repeat_penalty:1},creative:{temperature:1.05,top_p:.95,top_k:100,min_p:.02,repeat_penalty:1}};
// max_tokens 0: no limit but the context. A model that thinks first can need thousands of tokens before its answer.
function savedSampling(){
  const s=store.get("sampling",{});if(s.v===2)return s;
  // Up to 0.3.0 every setting was saved together: values that are the old defaults were not chosen.
  if(s.max_tokens===1024)delete s.max_tokens;
  if(s.temperature===0&&s.top_p===.95&&s.top_k===40&&s.min_p===.05&&s.repeat_penalty===1)for(const k in PRESETS.balanced)delete s[k];
  return s;
}
let samp=Object.assign({max_tokens:0,seed:""},PRESETS.balanced,savedSampling(),{v:2});
function buildFields(){
  $("#fields").innerHTML=FIELDS.map(([k,l,a,b,s])=>`<div class="fld"><label for="n_${k}">${l}</label><input type="number" id="n_${k}" data-k="${k}" min="${a}" max="${b}" step="${s}"${k==="max_tokens"?' placeholder="auto"':""}><input type="range" id="r_${k}" data-k="${k}" min="${a}" max="${b}" step="${s}" aria-label="${l}"></div>`).join("")+
    `<div class="fld"><label for="n_seed">Seed</label><input type="text" id="n_seed" inputmode="numeric" placeholder="default"></div>`;
  $("#fields").addEventListener("input",e=>{
    const k=e.target.dataset.k;
    if(k){const v=k==="max_tokens"&&!e.target.value?0:parseFloat(e.target.value);if(isFinite(v)){samp[k]=v;syncFields(e.target)}}
    else if(e.target.id==="n_seed")samp.seed=e.target.value.replace(/[^\d]/g,"");
    store.set("sampling",samp);updateSpecNote();
  });
  syncFields();
}
function syncFields(except){
  for(const [k] of FIELDS)for(const p of ["n_","r_"]){const el=$("#"+p+k);if(el!==except)el.value=p==="n_"&&k==="max_tokens"&&!samp[k]?"":samp[k]}
  $("#n_seed").value=samp.seed;
}
document.querySelectorAll("[data-preset]").forEach(b=>b.onclick=()=>{Object.assign(samp,PRESETS[b.dataset.preset]);store.set("sampling",samp);syncFields();updateSpecNote();toast(b.textContent+" preset")});
// Draft status: the server loads a draft model (status.model.speculative_active), but each turn
// reports whether it actually ran (timings.speculative / draft_steps / accepted_draft_tokens).
function specText(t){
  const d=t.draft_tokens>0?" of "+fint(t.draft_tokens):"";
  return `${fint(t.draft_steps)} steps · ${fint(t.accepted_draft_tokens)}${d} accepted · ${(t.acceptance_rate*100).toFixed(0)}% · ${fx(t.tokens_per_verify,2)}/verify`;
}
function updateSpecNote(){
  const n=$("#specNote"),p=$("#specPill"),loaded=!!(status&&status.model.speculative_active);
  const h=(status&&status.history)||[],t=lastTurn||h[h.length-1]||null;
  if(!loaded){n.hidden=true;return}
  let cls="warn",txt,pill="Draft model on standby";
  if(t&&t.speculative&&t.draft_steps>0){cls="ok";txt="Draft model ran on the last turn: "+specText(t)+".";pill="Draft model active"}
  else if(t){txt="Draft model did not run on the last turn.";pill="Draft model idle"}
  else{cls="";txt="Draft model ready. It speeds up generation without changing the sampling distribution. Each answer shows its acceptance rate.";pill="Draft model ready"}
  n.className="note "+cls;n.textContent=txt;n.hidden=false;
  p.textContent=pill;
}
function sampling(){
  const o={temperature:samp.temperature,top_p:Math.min(1,Math.max(.01,samp.top_p)),top_k:Math.max(0,Math.round(samp.top_k)),min_p:samp.min_p,repeat_penalty:samp.repeat_penalty};
  if(samp.max_tokens>0)o.max_tokens=Math.round(samp.max_tokens);
  if(samp.seed!=="")o.seed=Number(samp.seed);
  return o;
}
const sysEl=$("#sys");sysEl.value=store.get("system","");sysEl.oninput=()=>store.set("system",sysEl.value);
const formatEl=$("#responseFormat");
formatEl.value=store.get("responseFormat","text")==="json_object"?"json_object":"text";
formatEl.onchange=()=>store.set("responseFormat",formatEl.value);
// Both lists depend on the server: the levels come from the model's chat template, the defaults from its options.
const LEVELS={off:"Off",none:"None",on:"On",minimal:"Minimal",low:"Low",medium:"Medium",high:"High",xhigh:"Extra high",max:"Max"};
const thinkEl=$("#thinking"),keepEl=$("#keepAlive");
let thinkPick=store.get("thinking",""),keepPick=store.get("keepAlive","");
const levels=()=>status&&status.model.thinking||[];
const span=s=>s==null?"Never":s<=0?"After every reply":"After "+(s%3600===0?s/3600+" h":s%60===0?s/60+" min":fx(s,0)+" s");
function setOptions(el,list,pick){
  const html=list.map(([v,t])=>`<option value="${esc(v)}">${esc(t)}</option>`).join("");
  if(el.dataset.html!==html){el.dataset.html=html;el.innerHTML=html}
  if(document.activeElement!==el)el.value=list.some(([v])=>v===pick)?pick:"";
}
function paintModelSettings(){
  const m=status.model,name=l=>LEVELS[l]||l;
  $("#thinkRow").hidden=!levels().length;
  setOptions(thinkEl,[["",name(m.thinking_default)+" (default)"],...levels().filter(l=>l!==m.thinking_default).map(l=>[l,name(l)])],thinkPick);
  const keep=m.keep_alive,can="keep_alive" in m;
  $("#keepRow").hidden=!can;
  setOptions(keepEl,[["",span(keep)+" (default)"],...[["-1",null],["5m",300],["15m",900],["30m",1800],["1h",3600],["0",0]].filter(([,s])=>s!==(keep??null)).map(([v,s])=>[v,span(s)])],keepPick);
  $("#keepNote").hidden=!can||(keepEl.value===""?keep==null:keepEl.value==="-1");
}
// Another context length needs the model loaded again, so a choice is applied with a button.
const ctxEl=$("#context");
let ctxPick=0,ctxBusy=false,ctxError="";
const ctxText=n=>n%1048576===0?n/1048576+"M":n%1024===0?n/1024+"K":fint(n);
const contexts=()=>status&&status.model.contexts||[];
function paintContext(){
  const list=contexts(),now=status.model.context,std=list.find(c=>c.default);
  $("#ctxRow").hidden=!list.length;
  if(!list.length)return;
  const all=list.some(c=>c.context===now)?list:[...list,{context:now}].sort((a,b)=>a.context-b.context);
  if(ctxPick===now&&!ctxBusy)ctxPick=0;
  setOptions(ctxEl,all.map(c=>[String(c.context),ctxText(c.context)+" tokens"+(c.context===now?" (now)":c.default?" (default)":"")]),String(ctxPick||now));
  ctxEl.disabled=ctxBusy||generating;
  const pick=all.find(c=>c.context===ctxPick),note=$("#ctxNote");
  $("#ctxAsk").hidden=!pick||ctxBusy;$("#ctxApply").disabled=generating;
  note.classList.toggle("warn",!!ctxError&&!ctxBusy);
  note.textContent=ctxBusy?`Loading the model with ${ctxText(ctxPick)} tokens. This can take a minute.`:ctxError?ctxError:
    pick?(pick.vram?`Takes ${(pick.vram/GiB).toFixed(1)} GiB of VRAM${std&&pick.lost>=std.lost+.03?", which leaves less room for the model, so it may be slower":""}. `:"")+"The model is loaded again; your chat stays.":
    "How much of a conversation the model can keep.";
}
ctxEl.onchange=()=>{ctxPick=Number(ctxEl.value);ctxError="";paintContext()};
$("#ctxCancel").onclick=()=>{ctxPick=0;ctxError="";paintContext()};
$("#ctxApply").onclick=async()=>{
  if(!ctxPick||ctxBusy||generating)return;
  ctxBusy=true;ctxError="";paintContext();
  try{
    const r=await fetch("/api/context",{method:"POST",headers:hdr(true),body:JSON.stringify({context:ctxPick})});
    if(r.status===401)openKey();
    if(!r.ok)throw await httpFail(r);
    toast("Context length is now "+ctxText(ctxPick)+" tokens");
  }catch(e){ctxError=e.message||"The server did not answer."}
  ctxBusy=false;ctxPick=0;
  await poll();if(status)paintContext();
};
thinkEl.onchange=()=>{thinkPick=thinkEl.value;store.set("thinking",thinkPick)};
keepEl.onchange=()=>{keepPick=keepEl.value;store.set("keepAlive",keepPick);paintModelSettings()};
$("#sideBtn").onclick=()=>{const g=$("#chatGrid"),c=g.classList.toggle("collapsed");$("#sideBtn").textContent=c?"Show settings":"Hide settings";$("#sideBtn").setAttribute("aria-expanded",String(!c));store.set("sideCollapsed",c)};
if(store.get("sideCollapsed",false))$("#sideBtn").click();

/* ---------- chat ---------- */
let msgs=[];
const input=$("#input"),thread=$("#thread"),scroller=$("#msgs");
function autosize(){input.style.height="auto";input.style.height=Math.min(input.scrollHeight,220)+"px"}
input.addEventListener("input",autosize);
input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229){e.preventDefault();send()}});
$("#sendBtn").onclick=send;
$("#stopBtn").onclick=()=>controller&&controller.abort();
$("#newChat").onclick=()=>{if(generating&&controller)controller.abort();msgs=[];shots=[];paintShots();render();input.focus()};

/* ---------- images: file button, paste, drop ---------- */
const MAX_SHOTS=32,SHOT_SIDE=2560; // The server shrinks images further; this only keeps requests small.
let shots=[];
const canSee=()=>!!(status&&status.model.vision_model);
function paintAttach(){$("#attachBtn").hidden=!canSee()}
function paintShots(){
  const e=$("#shots");e.hidden=!shots.length;
  e.innerHTML=shots.map((u,i)=>`<div class="shot"><img src="${esc(u)}" alt="Image ${i+1} to send"><button data-drop="${i}" aria-label="Remove image ${i+1}">×</button></div>`).join("");
}
const dataUrl=b=>new Promise((ok,no)=>{const r=new FileReader();r.onload=()=>ok(r.result);r.onerror=()=>no(r.error);r.readAsDataURL(b)});
async function readShot(file){
  const bmp=await createImageBitmap(file),k=Math.min(1,SHOT_SIDE/Math.max(bmp.width,bmp.height));
  if(k===1&&/^image\/(png|jpeg)$/.test(file.type)&&file.size<6e6){bmp.close();return dataUrl(file)}
  const c=document.createElement("canvas");c.width=Math.max(1,Math.round(bmp.width*k));c.height=Math.max(1,Math.round(bmp.height*k));
  const g=c.getContext("2d");g.fillStyle="#fff";g.fillRect(0,0,c.width,c.height);g.imageSmoothingQuality="high";g.drawImage(bmp,0,0,c.width,c.height);bmp.close();
  return c.toDataURL("image/jpeg",.93);
}
async function addShots(files){
  const list=[...files].filter(f=>f.type.startsWith("image/"));if(!list.length)return;
  if(!canSee()){toast("Start mofu serve with --mmproj to send images");return}
  const used=shots.length+msgs.reduce((n,m)=>n+(m.images?m.images.length:0),0);
  if(used+list.length>MAX_SHOTS)toast("A chat holds at most "+MAX_SHOTS+" images");
  for(const f of list.slice(0,Math.max(0,MAX_SHOTS-used))){
    try{shots.push(await readShot(f))}catch{toast("Cannot read "+(f.name||"this image"))}
    paintShots();
  }
  input.focus();
}
$("#attachBtn").onclick=()=>$("#files").click();
$("#files").onchange=e=>{addShots(e.target.files);e.target.value=""};
$("#shots").addEventListener("click",e=>{const b=e.target.closest("[data-drop]");if(b){shots.splice(+b.dataset.drop,1);paintShots();input.focus()}});
input.addEventListener("paste",e=>{const f=[...e.clipboardData.files];if(f.some(x=>x.type.startsWith("image/"))){e.preventDefault();addShots(f)}});
const col=$("#chatGrid .col"),carries=e=>[...e.dataTransfer.types].includes("Files");
col.addEventListener("dragover",e=>{if(carries(e)){e.preventDefault();col.classList.add("drop")}});
col.addEventListener("dragleave",e=>{if(!col.contains(e.relatedTarget))col.classList.remove("drop")});
col.addEventListener("drop",e=>{if(carries(e)){e.preventDefault();col.classList.remove("drop");addShots(e.dataTransfer.files)}});
function metaHtml(m){
  const p=[],t=m.timings;
  if(t){
    p.push(`<span class="pill warm">${fx(t.decode_tok_s)} tok/s</span>`,`<span class="pill">${fint(t.predicted_n)} tokens</span>`,`<span class="pill">first token ${fint(t.ttft_ms)} ms</span>`,`<span class="pill">prompt ${fx(t.prompt_tok_s,0)} tok/s</span>`);
    p.push(kvHit(t));
    if(t.image_tokens>0)p.push(`<span class="pill" title="Time to read the images before the prompt">image ${fint(t.image_tokens)} tokens${t.image_ms>=1?" · "+fint(t.image_ms)+" ms":""}</span>`);
    if(t.speculative&&t.draft_steps>0)p.push(`<span class="pill warm" title="Draft model ran on this turn">draft ${esc(specText(t))}</span>`);
    else if(m.specLoaded)p.push('<span class="pill" title="The draft model did not run on this turn">draft off</span>');
  }else if(m.client&&m.client.pieces){
    p.push(`<span class="pill">first token ${fint(m.client.ttft)} ms</span>`,`<span class="pill">${fint(m.client.pieces)} chunks · ${fx(m.client.rate)}/s</span>`);
  }
  if(m.stopped)p.push(`<span class="pill hot">cancelled${m.content?"":" before first token"}</span>`);
  else if(m.finish==="length")p.push('<span class="pill warm">max tokens</span>');
  if(m.note)p.push(`<span class="pill">${esc(m.note)}</span>`);
  return p.join("");
}
function thinkHtml(m){return `<details class="think"${m.thinkOpen?" open":""}><summary>${m.streaming&&!m.content?"Thinking…":"Thinking"}</summary><div>${esc(m.think)}</div></details>`}
function emptyHtml(m){
  if(m.finish!=="length"||!m.think)return '<p class="sub">(no text)</p>';
  return `<p class="note warn">${m.limit?`The model was still thinking when the reply reached ${fint(m.limit)} tokens. Raise Max tokens or clear it (auto), then regenerate.`:"The model was still thinking when the context filled up. Start a new chat, or "+(contexts().length?"choose a longer context length in the settings.":"restart mofu serve with a larger --ctx.")}</p>`;
}
function msgHtml(m,i){
  const last=i===msgs.length-1;
  if(m.role==="user")return `<div class="msg user"><div class="bubble">${m.images?`<div class="pics">${m.images.map((u,k)=>`<img src="${esc(u)}" alt="Attached image ${k+1}">`).join("")}</div>`:""}${m.content?`<div class="body">${esc(m.content)}</div>`:""}</div></div>`;
  const body=m.content.trim()?md(m.content):m.streaming?(m.think?"":phaseLine()):m.error||m.stopped?"":emptyHtml(m);
  const acts=m.streaming?"":`<span class="acts">${m.content?`<button class="btn sm ghost" data-act="copy" data-i="${i}">Copy</button>`:""}${last?`<button class="btn sm ghost" data-act="regen" data-i="${i}">${m.error||m.stopped?"Retry":"Regenerate"}</button>`:""}</span>`;
  const err=m.error?`<div class="err" role="alert"><b>${esc(m.error.title)}</b>${esc(m.error.message)}${m.error.hint?`<span class="sub">${esc(m.error.hint)}</span>`:""}</div>`:"";
  return `<div class="msg assistant"><img class="av" src="${ART.face}" alt="mofu"><div class="bubble"><div id="t${i}">${m.think?thinkHtml(m):""}</div><div class="body${m.streaming?" cursor":""}" id="b${i}">${body}</div>${err}<div class="meta" id="m${i}">${metaHtml(m)}${acts}</div></div></div>`;
}
const STARTERS=[
  ["Explain RDNA 4","Explain what is new in AMD RDNA 4 GPUs in three short bullet points."],
  ["Write code","Write a Python function that checks whether a string is a palindrome, with two tests."],
  ["Summarize","Summarize the pros and cons of running a language model locally instead of in the cloud."],
  ["한국어로 대화","한국어로 자기소개를 세 문장으로 해 주세요."],
];
function welcome(){
  const name=status?esc(status.model.name):"the loaded model";
  return `<div class="empty"><img src="${ART.hello}" alt="The mofu fox mascot waving"><div><h2>Hi! What shall we do?</h2><p class="lead"><b>${name}</b> is running on this PC. Your messages stay here.</p>`+
    `<div class="chips">${STARTERS.map(([l,p],k)=>`<button class="chip" data-start="${k}" title="${esc(p)}"${generating?" disabled":""}>${esc(l)}</button>`).join("")}</div></div></div>`;
}
function render(){
  if(!msgs.length)thread.innerHTML=welcome();
  else thread.innerHTML=msgs.map(msgHtml).join("");
  $("#turnInfo").textContent=msgs.length?Math.ceil(msgs.length/2)+" turn"+(msgs.length>2?"s":""):"";
  paintGreeting();scrollDown(true);
}
function nearBottom(){return scroller.scrollHeight-scroller.scrollTop-scroller.clientHeight<120}
function scrollDown(force){if(force||nearBottom())scroller.scrollTop=scroller.scrollHeight}
let raf=0;
function paintLast(){if(raf)return;raf=requestAnimationFrame(()=>{raf=0;const i=msgs.length-1,m=msgs[i],stick=nearBottom();if(!m||!m.streaming)return; // render() drew the final state
  const b=$("#b"+i);if(b&&(m.content||m.think))b.innerHTML=md(m.content);
  const t=$("#t"+i);if(t&&m.think&&t.dataset.n!==m.think.length+"|"+!!m.content){t.dataset.n=m.think.length+"|"+!!m.content;const d=t.querySelector("details");if(d)m.thinkOpen=d.open;t.innerHTML=thinkHtml(m);const x=t.querySelector("details>div");x.scrollTop=x.scrollHeight}if(stick)scrollDown(true)})}
thread.addEventListener("click",e=>{
  const s=e.target.closest("[data-start]");
  if(s){if(!generating){input.value=STARTERS[+s.dataset.start][1];autosize();send()}return}
  const b=e.target.closest("[data-act]");if(!b)return;const i=+b.dataset.i;
  if(b.dataset.act==="copy")copyText(msgs[i].content);
  if(b.dataset.act==="regen"&&!generating){msgs.splice(i,1);const a={role:"assistant",content:"",streaming:true};msgs.push(a);render();run(a)}
});
function setGenerating(on){generating=on;$("#sendBtn").hidden=on;$("#stopBtn").hidden=!on;setConn();if(status)paintContext();if(!on)$("#live").textContent=""}
const HINTS={400:"The server rejected this request as unsupported or invalid (for example tools or n > 1).",401:"This server needs an API key: use the API key button.",403:"Open this page via http://localhost or 127.0.0.1, or restart mofu serve with --allow-origin or --api-key.",404:"Unknown endpoint: is this a mofu server?",413:"The conversation exceeds the server's request size limit. Start a new chat.",503:"The server is busy, or the memory for the model is in use. Try again shortly."};
function failure(status,message){
  const title=status?(status>=500?"Server error":"Request rejected")+" · HTTP "+status:"Generation failed";
  if(status===400&&/within the session context/.test(message||""))return {title,message:"This chat no longer fits into the context of the model.",hint:contexts().length?"Start a new chat, or choose a longer context length in the settings.":"Start a new chat, or restart mofu serve with a larger --ctx."};
  return {title,message:message||"",hint:HINTS[status]||(status>=500?"Check the mofu serve console for details.":"")};
}
async function httpFail(r){const e=await r.json().catch(()=>null);const x=new Error(e&&e.error&&e.error.message||r.statusText||"");x.http=r.status;return x}
function send(){
  const text=input.value.trim();if(!text&&!shots.length||generating)return;
  input.value="";autosize();
  const m={role:"user",content:text};if(shots.length)m.images=shots;
  msgs.push(m);shots=[];paintShots();
  const a={role:"assistant",content:"",streaming:true};msgs.push(a);render();run(a);
}
function conversation(){
  const out=[],sys=sysEl.value.trim();if(sys)out.push({role:"system",content:sys});
  for(const m of msgs){if(m.streaming||(m.role==="assistant"&&!m.content))continue;
    out.push({role:m.role,content:m.images?[...m.images.map(url=>({type:"image_url",image_url:{url}})),...(m.content?[{type:"text",text:m.content}]:[])]:m.content})}
  return out;
}
async function run(a){
  const body=Object.assign({model:status?status.model.name:"model",stream:true,messages:conversation()},sampling());
  body.response_format={type:formatEl.value};
  if(levels().includes(thinkPick))body.reasoning_effort=thinkPick;
  if(keepPick&&status&&"keep_alive" in status.model)body.keep_alive=keepPick;
  controller=new AbortController();setGenerating(true);
  a.specLoaded=!!(status&&status.model.speculative_active);setPhase("loading");
  const tick=setInterval(paintPhase,200);
  const t0=performance.now();let first=0,pieces=0;
  const post=()=>fetch("/v1/chat/completions",{method:"POST",headers:hdr(true),body:JSON.stringify(body),signal:controller.signal});
  try{
    let r=await post();
    if(r.status===400&&body.max_tokens){
      const x=await httpFail(r);
      if(!/fit within/.test(x.message))throw x;
      delete body.max_tokens;a.note="max tokens: auto";r=await post();
    }
    a.limit=body.max_tokens||0;
    if(r.status===401){authOn=true;$("#keyBtn").hidden=false;openKey();const x=new Error("This server requires an API key.");x.http=401;throw x}
    if(!r.ok)throw await httpFail(r);
    setPhase("prefill");
    const rd=r.body.getReader(),dec=new TextDecoder();let buf="";
    const frame=f=>{
      for(const line of f.split("\n")){
        if(!line.startsWith("data:"))continue;const d=line.slice(5).trim();if(!d||d==="[DONE]")continue;
        let j;try{j=JSON.parse(d)}catch{continue}
        if(j.error){a.error=failure(0,j.error.message||"generation failed");continue}
        const c=j.choices&&j.choices[0];
        const say=c&&c.delta&&c.delta.content||"",thought=c&&c.delta&&c.delta.reasoning_content||"";
        if(say||thought){
          if(!first){first=performance.now();setPhase("gen")}pieces++;a.content+=say;if(thought)a.think=(a.think||"")+thought;paintLast();
          const el=(performance.now()-first)/1000;$("#live").textContent=pieces+" tok"+(el>.25?" · "+(pieces/el).toFixed(1)+" tok/s":"");
        }
        if(c&&c.finish_reason)a.finish=c.finish_reason;
        if(j.timings)a.timings=j.timings;
      }
    };
    for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let k;while((k=buf.indexOf("\n\n"))>=0){frame(buf.slice(0,k));buf=buf.slice(k+2)}}
    if(buf.trim())frame(buf);
  }catch(e){
    if(e.name==="AbortError")a.stopped=true;
    else if(e.http)a.error=failure(e.http,e.message);
    else a.error={title:"Connection failed",message:e.message||String(e),hint:"Could not reach the server. Is mofu serve still running?"};
  }finally{
    clearInterval(tick);
    const el=first?(performance.now()-first)/1000:0;
    a.client={ttft:first?first-t0:0,pieces,rate:el>0?pieces/el:0};
    if(a.timings)lastTurn=a.timings;
    a.streaming=false;controller=null;setGenerating(false);
    setPhase(a.stopped?"cancel":a.error?"error":"idle");
    render();updateSpecNote();poll();input.focus();
  }
}

/* ---------- boot ---------- */
// Another local web UI that ran on this address may have left a service worker, which would show its page again on
// the next refresh. This page has none of its own. Saved data stays.
if(navigator.serviceWorker)navigator.serviceWorker.getRegistrations().then(rs=>rs.forEach(r=>r.unregister())).catch(()=>{});
buildFields();render();show(location.hash.slice(1)||"chat");
probeAuth().then(()=>{poll().then(()=>{render();renderApi()});loop()});
