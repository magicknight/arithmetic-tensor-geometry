"use strict";
const $ = id => document.getElementById(id);
const t = (en, zh) => document.documentElement.lang === "en" ? en : zh;
const green = "#086457", rust = "#aa3b16", ink = "#102e3c";
const demos = {
  shadow: [t("Preface · Chapter 3", "引言与第三章"), t("Can shadows reveal a perimeter?", "只看影子，能算出周长吗？"),
    t("The base has length two. Rotate the triangle against a fixed screen. Each direction gives one width. Compare half the integral over all directions from 0° to 180° with half the perimeter.", "三角形的底边长为 2。转动三角形，每个方向都会在屏幕上留下一段影子。把影宽从 0 到 π 积分后除以二，与半周长比较。"),
    [["h", t("Height", "顶点高度"), 0, 1.25, .01, .75], ["theta", t("Direction", "投影方向"), 0, 180, 1, 27]]],
  ranks: [t("Chapters 1 and 4", "第一章与第四章"), t("Three ties. What breaks them?", "切秩相同，差距在哪里？"),
    t("Rows give Alice’s index. Columns give Bob’s and Charlie’s indices in order. Every row has a 1 and no two rows share a filled column. Symmetry gives the same rank at all three cuts.", "行对应 A，列依次对应有序对 BC。深色格为 1，其余为 0。每行都非零，任意两行的深色格都不在同一列。由对称性，三个割的秩相同。"),
    [["d", t("Local dimension", "局部维数"), [3, 4], 4]]],
  gibbs: [t("Chapter 4", "第四章"), t("How much should each branch count?", "两个分支各占多少？"),
    t("The scores are 1 and 3. Mix the branches with probabilities p and 1 − p. A bonus of a times the binary entropy rewards mixing. Move p to find the highest total.", "两个分支得分分别为 1 和 3，以概率 p 和 1 − p 选择。除平均分外，混合还会获得二元熵的 a 倍作为奖励。改变 p，寻找总分最高点。"),
    [["a", t("Entropy weight a", "熵权重 a"), .5, 4, .1, 1], ["p", t("First branch p", "第一分支概率 p"), 0, 1, .001, .5]]],
  adic: [t("Chapters 5 and 8", "第五章与第八章"), t("Large and small at once?", "一个数能同时很大又很小吗？"),
    t("Compare the same rational number x = 2ᵏ on the real line and at the prime 2. The bars show base-two logarithms of the absolute values. All other prime factors contribute zero on this scale.", "对同一个有理数 x = 2ᵏ，分别计算实绝对值和二进绝对值。条形图画出以 2 为底的对数。在这个例子里，其余素位的对数贡献都是零。"),
    [["k", t("Exponent k", "指数 k"), -10, 10, 1, 4]]]
};
let current, state;
const svg = body => '<svg aria-hidden="true" viewBox="0 0 400 245" width="400" height="245">'+body+'</svg>';
const line = (x,y,u,v,color=ink,w=1,dash="") =>
  `<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="${w}" stroke-dasharray="${dash}"/>`;
const label = (x,y,text,color=ink,anchor="middle") =>
  `<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${color}" font-size="16">${text}</text>`;
const dot = (x,y,c,r=5) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`;
function output(graph, one, two, note) {
  $("graph").innerHTML = graph;
  $("values").innerHTML = [one,two].map(([k,v]) => `<div><small>${k}</small><b>${v}</b></div>`).join("");
  $("takeaway").textContent = note;
}
function shadow({h,theta}) {
  const a = theta*Math.PI/180, c = Math.cos(a), s = Math.sin(a);
  const pts = [[-1,0],[1,0],[0,h]].map(([x,y])=>[x*c+y*s,x*s-y*c]);
  const xs = pts.map(p=>p[0]), ys = pts.map(p=>p[1]);
  const min = Math.min(...xs), max = Math.max(...xs);
  const mid = (Math.min(...ys)+Math.max(...ys))/2;
  const xy = pts.map(([x,y])=>[200+76*x,99+76*(y-mid)]);
  let body = line(20,199,380,199,"#93aaa4") + line(200+76*min,199,200+76*max,199,rust,4);
  body += `<polygon points="${xy.map(p=>p.join(",")).join(" ")}" stroke="${green}" stroke-width="2.5" fill="#dceae3"/>`;
  xy.forEach(([x,y],i) => {
    const dx = [-c,c,s][i], dy = [-s,s,-c][i];
    body += line(x,y,x,199,"#678b83",1.2,"4 4")+dot(x,y,green)+dot(x,199,rust,4);
    body += label(x+dx*19+(Math.abs(dx)<.28?14:0),Math.min(186,Math.max(16,y+dy*19+5)),"ABC"[i]);
  });
  const n=8192;
  let integral=0;
  for(let j=0;j<n;j++){
    const u=(j+.5)*Math.PI/n, b=Math.abs(Math.cos(u));
    integral += b+Math.max(b,h*Math.sin(u));
  }
  output(svg(body+label(200,229,t("Width ","影宽 ")+(max-min).toFixed(3),rust)),
    [t("Half the integral","影宽积分的一半"),(integral*Math.PI/(2*n)).toFixed(4)],
    [t("Half-perimeter","半周长"),(1+Math.hypot(1,h)).toFixed(4)],
    t("The first value uses 8,192 midpoint samples. The second uses the side lengths. Chapter 3 proves the identity.","左侧用 8192 个中点方向求和，右侧直接用边长计算。恒等式的证明见第三章。"));
}
function ranks({d}) {
  let graph="";
  for (const shared of [true,false]) {
    const caption = (shared?t("Shared label","共享标签"):t("Three-wire sum","三线和"))+"  ·  "+t("rank ","秩 ")+d;
    graph+=`<small>${caption}</small><div class="matrix" aria-hidden="true" style="grid-template-columns:repeat(${d*d},1fr)">`;
    for(let a=0;a<d;a++)for(let b=0;b<d;b++)for(let c=0;c<d;c++) {
      const on=shared ? a===b&&b===c : [a,b,c].filter(x=>x===0).length===1 && (a===b||b===c||a===c);
      graph+=on?'<i class="on"></i>':"<i></i>";
    }
    graph+="</div>";
  }
  output(graph, [t("Shared label · H","共享标签 · H"),(1.5*Math.log2(d)).toFixed(4)],
    [t("Three-wire sum · H","三线和 · H"),(Math.log2(d-1)+1.5*Math.log2(3)-1).toFixed(4)],
    d===4?t("The equilateral functional H cannot increase under local maps. The sum cannot yield the shared label at unit asymptotic rate.","单位等边三角形上的泛函 H 在局部线性映射下不会增大。三线和到共享标签的渐近转换率达不到 1。"):
    t("The two exact values agree. This single functional cannot decide whether conversion is possible.","两个精确值相同。单凭这个泛函，无法判断能否转换。"));
}
function gibbs({a,p}) {
  const ent=x=>x===0?0:-x*Math.log2(x);
  const score=x=>3-2*x+a*(ent(x)+ent(1-x));
  const optimum=1/(1+2**(2/a));
  const X=x=>39+333*x, Y=y=>207-29*y;
  let body="";
  for (const y of [1,3,5]) body+=line(39,Y(y),372,Y(y),"#becfc7")+label(20,Y(y)+5,y);
  const path=Array.from({length:251},(_,i)=>[X(i/250),Y(score(i/250))].join(",")).join(" ");
  body+=`<polyline fill="none" stroke="${green}" stroke-width="3" points="${path}"/>`;
  body+=line(X(optimum),Y(score(optimum)),X(optimum),207,green,1.6,"4 3")+dot(X(optimum),Y(score(optimum)),green,6);
  body+=line(39,207,372,207)+label(39,231,0)+label(205,231,"p")+label(372,231,1);
  body+=line(X(p),Y(score(p)),X(p),207,rust,2)+dot(X(p),Y(score(p)),rust);
  output(svg(body),[t("Maximum","极大值"),score(optimum).toFixed(4)],[t("Current score","当前得分"),score(p).toFixed(4)],
    t("The dashed line marks the optimum at p ≈ ","虚线对应最优概率 p ≈ ")+optimum.toFixed(4)+t(". The orange point is your choice.","。橙点是你选择的概率。"));
}
function adic({k}) {
  let body=line(200,30,200,185,ink);
  for(const [index,v] of [k,-k].entries()) {
    const y=75+index*70;
    body+=line(200,y,200+v*15,y,index?rust:green,23)+label(200,y-22,(index?t("2-adic","二进"):t("Real","实数"))+"  ·  "+v);
  }
  body+=label(50,211,"−10")+label(200,211,"0")+label(350,211,"10");
  const f=n=>n<0?"1 / "+2**(-n):String(2**n);
  output(svg(body),["|x|∞",f(k)],["|x|₂",f(-k)],t("Their product is exactly 1. Increasing k by one doubles the real size and halves the 2-adic size.","两者乘积恒为 1。指数每增加 1，实绝对值翻倍，二进绝对值减半。"));
}
function render() {
  for(const el of document.querySelectorAll("[data-prop]")) {
    if(el.tagName==="OUTPUT") el.textContent=state[el.dataset.prop]+(el.dataset.prop==="theta"?"°":"");
    else el.setAttribute("aria-pressed",Number(el.value)===state.d);
  }
  ({shadow,ranks,gibbs,adic})[current](state);
}
function select(name) {
  current=name;
  const [chapter,prompt,desc,controls]=demos[name];
  $("chapter").textContent=chapter;
  $("prompt").textContent=prompt;
  $("description").textContent=desc;
  $("inputs").replaceChildren();
  document.querySelectorAll("[data-demo]").forEach(el=>el.setAttribute("aria-pressed",el.dataset.demo===name));
  state={};
  for(const [key,title,min,max,step,initial] of controls) {
    const box=document.createElement("div");
    if(Array.isArray(min)){
      state[key]=max;
      box.className="selector";
      box.textContent=title;
      min.forEach(value=>{
        const option=document.createElement("button");
        option.textContent=value;option.value=value;option.dataset.prop=key;
        option.onclick=()=>{state[key]=value;render()};
        box.append(option);
      });
    } else {
      state[key]=initial;
      box.innerHTML=`<label for="input-${key}">${title}<output data-prop="${key}" for="input-${key}"></output></label><input id="input-${key}" type="range" min="${min}" max="${max}" step="${step}" value="${initial}">`;
      box.querySelector("input").oninput=e=>{state[key]=e.target.valueAsNumber;render()};
    }
    $("inputs").append(box);
  }
  render();
}
function navigate(){
  const key=location.hash.slice(1);
  if(Object.hasOwn(demos,key)){
    select(key);$("explore").scrollIntoView();
  } else if(!current)select("shadow");
}
$("reset").onclick=()=>select(current);
document.querySelectorAll("[data-demo]").forEach(el=>el.onclick=()=>{
  select(el.dataset.demo);
  history.replaceState(null, "", "#"+current);
});
document.querySelector(".language").onclick=e=>{
  const key=location.hash.slice(1);
  e.currentTarget.hash=Object.hasOwn(demos,key)||key==="explore"?current:key;
};
window.addEventListener("hashchange",navigate);
navigate();
