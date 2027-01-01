"use strict";

const $ = selector => document.querySelector(selector);
const query = $("#query"), answer = $("#answer"), modal = $("#modal"), body = $("#body");
const readings = new Map();
const won = value => value.toLocaleString("ko-KR") + "원";
const optionName = o => o.label + " · " + won(o.price);
const date = iso => new Date(iso).toLocaleString("ko-KR", {
  timeZone:"Asia/Seoul", year:"numeric", month:"long", day:"numeric", hour:"numeric", minute:"2-digit"
});
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function action(label, fn, cls) {
  const button = el("button", label, cls);
  button.type = "button";
  button.onclick = fn;
  return button;
}
async function post(url, input) {
  const res = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(input)});
  const data = await res.json();
  if (!res.ok) {
    const info = data.detail;
    const error = new Error(typeof info === "string" ? info : info?.message || "입력한 내용을 확인해 주세요.");
    error.id = info?.run_id;
    throw error;
  }
  return data;
}
function retry(node, error, again) {
  node.replaceChildren(el("p", error instanceof TypeError ? "서버에 연결하지 못했어요. 연결을 확인해 주세요." : error.message, "caution"),
    action("다시 시도", again,"secondary"));
  if (error.id) node.append(el("small","실행 ID " + error.id));
}
function openModal(title) {
  $("#dialog-title").textContent = title;
  body.replaceChildren();
  modal.showModal();
  modal.scrollTop = 0;
}
$("#close").onclick = () => modal.close();
$("#help").onclick = () => {
  openModal("이용 안내");
  body.append(el("h2","더 잘 맞는 원두를 고르는 법"),
    el("p","기억에 남는 향이나 피하고 싶은 맛, 마시는 방법을 편하게 적어보세요. 예산이 있다면 한 봉지 가격인지, 100g당 금액인지 알려주세요."),
    el("p","매 요청은 새로 시작해요. 조건을 바꾸고 싶을 때는 ‘요청 수정’을 눌러 기존 문장을 고쳐주세요."),
    el("p","언스페셜티의 수집 당시 정보로 추천해요. 판매 페이지에는 여러 원두가 함께 있어요. 상품명과 용량을 복사해 찾고 현재 가격과 재고를 확인해 주세요."),
    el("p","요청은 외부 모델 서비스로 전송되며 진단 기록이 로컬에 남아요. 개인정보는 입력하지 마세요."));
};

function purchase(card) {
  const p = card.product, area = el("div", "", "purchase"), select = el("select");
  select.setAttribute("aria-label",p.name + " 용량과 가격");
  for (const o of card.matching) select.add(new Option(optionName(o),o.label));
  select.dataset.bean = p.id;
  select.value = card.selectedLabel || card.matching[0].label;
  select.onchange = () => {
    card.selectedLabel = select.value;
    for(const other of document.querySelectorAll("select")) {
      if(other.dataset.bean===p.id) other.value=select.value;
    }
  };
  const copy = action("상품명·용량 복사", async () => {
    const text = [p.roastery,p.name,select.value].join(" · ");
    try {
      await navigator.clipboard.writeText(text);
      copy.textContent = "복사했어요";
      setTimeout(() => copy.textContent = "상품명·용량 복사",2300);
    } catch { window.prompt("아래 상품명과 용량을 복사하세요.", text); }
  });
  const link = el("a","판매 페이지 ↗","primary");
  link.href = p.url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.setAttribute("aria-label", p.name + " 판매 페이지 (새 창)");
  area.append(select,copy,link,el("small",date(p.fetched_at)+" 수집 · 판매처에서 상품명과 용량을 찾아 현재 가격과 재고를 확인해 주세요."));
  return area;
}
function details(label) {
  const box = el("details");
  box.append(el("summary",label));
  return box;
}
async function loadReading(p,runId,area) {
  area.replaceChildren(el("p","이 원두의 이야기를 준비하고 있어요. 아래에서 원문을 먼저 읽을 수 있어요.","wait"));
  const key = p.snapshot + "/" + p.id;
  if (!readings.has(key)) {
    readings.set(key, post("/api/products/" + encodeURIComponent(p.id) + "/commentary", {
      snapshot:p.snapshot,recommendation_id:runId
    }));
  }
  try {
    const {guide} = await readings.get(key);
    area.replaceChildren(el("h3",guide.title),...guide.paragraphs.map(text => el("p",text)));
    if (guide.focus) area.append(el("p","한 모금 마실 때 · " + guide.focus,"focus"));
  } catch(error) {
    readings.delete(key);
    retry(area,error,() => loadReading(p,runId,area));
  }
}
function openDetail(card,runId) {
  const p = card.product;
  openModal("도슨트 해설");
  const area = el("div");
  area.setAttribute("aria-live","polite");
  const source = details("전문가의 원천 큐레이션 전체");
  source.append(el("small","언스페셜티 · " + p.roastery));
  for (const [key,value] of Object.entries(p.source)) {
    source.append(el(key.startsWith("H") ? "h3":"p",value));
  }
  const specs = details("상품 상세 정보와 전체 판매 옵션");
  for (const value of Object.values(p.specs)) specs.append(el("p",value));
  specs.append(el("p","수집 당시 판매 옵션 · " + p.offers.map(optionName).join(" / ")));
  body.append(el("div",p.roastery,"tag"),el("h2",p.name),area,source,specs,purchase(card));
  loadReading(p,runId,area);
}
function displayCard(card, index, result) {
  const p = card.product, article = el("article","","card");
  const pick = result.mode === "pick" && index === 0 && result.cards.length > 1;
  article.append(el("div",(pick ? "우선 추천　·　":"") + p.roastery,"tag"),el("h2",p.name));
  const notes = Object.values(p.specs).filter(s => /^(컵 노트|산미 |바디감 )/.test(s));
  if (notes.length) article.append(el("p",notes.join("　/　"),"notes"));
  if (card.comparison) article.append(el("p",card.comparison,"notes"));
  article.append(el("h3",card.title),el("p",card.reason),el("p",card.experience));
  if (card.caution) article.append(el("p",card.caution,"caution"));
  const block = el("blockquote");
  const lines = Object.entries(card.evidence).filter(([k])=>k in p.source).map(([,v])=>v);
  const quote = lines.join(" … ");
  const excerpt = el("p","“"+quote+"”");
  block.append(excerpt,el("small","언스페셜티 원천 큐레이션"));
  if (quote.length > 190) {
    const more = action("인용문 전체 보기", () => {
      const collapsed = excerpt.classList.toggle("excerpt");
      more.textContent = collapsed ? "인용문 전체 보기" : "접기";
      more.setAttribute("aria-expanded",String(!collapsed));
    });
    excerpt.className = "excerpt";
    more.setAttribute("aria-expanded","false");
    block.append(more);
  }
  const facts = Object.entries(card.evidence).filter(([k,v])=>k in p.specs && !notes.includes(v));
  for (const [,value] of facts) block.append(el("small",value));
  if (card.knowledge.length) block.append(el("small","참고한 커피 지식 · " + card.knowledge.join(", ")));
  article.append(block,action("도슨트 해설과 원문 보기 →",()=>openDetail(card,result.run_id),"secondary"),purchase(card));
  return article;
}
function render(result) {
  const headings = {pick:"먼저 권하고 싶은 원두",peers:"취향에 따라 골라보세요",none:"맞는 원두를 찾지 못했어요",clarify:"조금 더 알려주세요"};
  answer.replaceChildren(el("h1",result.cards.length===1 ? "이 원두를 추천해요" : headings[result.mode]),el("p",result.summary));
  for (const notice of result.notices) answer.append(el("p",notice,"caution"));
  result.cards.forEach((c,i) => answer.append(displayCard(c,i,result)));
  if (!result.cards.length) answer.append(action("요청 수정하기",edit,"secondary"));
  answer.append(el("small","실행 ID " + result.run_id));
}
let version=0;
async function recommend() {
  const current=++version;
  const value=query.value.trim();
  if (!value) { query.focus(); return; }
  $("#home").hidden=true;
  $("#results").hidden=false;
  $("#asked").textContent=value;
  answer.replaceChildren(el("p","요청에 어울리는 원두를 찾아 원문을 비교하고 있어요.","wait"));
  window.scrollTo(0,0);
  answer.focus({preventScroll:true});
  try {
    const result=await post("/api/recommendations",{query:value});
    if(current===version) render(result);
  } catch(error) {
    if(current===version) retry(answer,error,recommend);
  }
}
function count() { $("#count").textContent = query.value.length.toLocaleString("ko-KR")+" / 1,600"; }
function edit() {
  version++;
  $("#results").hidden=true;
  $("#home").hidden=false;
  query.focus();
  count();
}
$("#edit").onclick=edit;
$("#reset").onclick=()=>{query.value="";edit();};
query.oninput=()=>{query.setCustomValidity("");count();};
for(const btn of document.querySelectorAll("#examples button")) {
  btn.onclick=()=>{query.value=btn.querySelector("span").textContent; query.setCustomValidity(""); edit();};
}
$("#request").onsubmit=event=>{
  event.preventDefault();
  if (!query.value.trim()) {query.setCustomValidity("원하는 커피를 적어 주세요.");query.reportValidity();return;}
  recommend();
};
