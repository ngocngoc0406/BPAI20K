"""Build ONE self-contained HTML labelling tool for the night re-labelling round (data/n3_night/gan_nhan_anh_dem.html).

  python -m scripts.n3_night_label_tool

Everyone gets the same file. Each annotator picks their name, sees the 50 images in their own shuffled order (taken from
goi_<name>/phieu_<name>.csv), answers with buttons, and downloads phieu_<name>.csv in exactly the sheet format. Answers are
autosaved in that browser only (localStorage): nobody sees anyone else's answers. No score, no source video, no key inside.
"""
import base64
import csv
import html
import json
import re
from pathlib import Path

from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/n3_night"
PEOPLE = {"A1": "Người gán 1", "A2": "Người gán 2", "A3": "Người gán 3", "A4": "Người gán 4"}


def md_to_html(md: str) -> str:
    """Tiny converter for the guideline (headings, tables, lists, code blocks, bold, inline code)."""
    def inline(s):
        s = html.escape(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", s))
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append("<pre>" + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-| ]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in rows[0]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows[1:]) + "</table>")
            continue
        m = re.match(r"^(#{1,3}) (.*)", ln)
        if m:
            out.append(f"<h{len(m.group(1)) + 1}>{inline(m.group(2))}</h{len(m.group(1)) + 1}>")
        elif re.match(r"^\d+\. ", ln) or ln.startswith("- "):
            tag = "ol" if ln[0].isdigit() else "ul"
            items = []
            while i < len(lines) and (re.match(r"^\d+\. ", lines[i]) or lines[i].startswith("- ")):
                items.append(re.sub(r"^(\d+\. |- )", "", lines[i]))
                i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
            continue
        elif ln.strip():
            out.append(f"<p>{inline(ln)}</p>")
        i += 1
    return "\n".join(out)


def main():
    orders = {}
    for key in PEOPLE:
        with open(next((BASE / f"goi_{key}").glob("phieu_*.csv")), encoding="utf-8-sig") as f:
            orders[key] = [r["task_id"] for r in csv.DictReader(f)]
    ids = sorted(orders["A1"])
    assert all(sorted(o) == ids for o in orders.values()), "packages do not contain the same images"
    images = {t: base64.b64encode((BASE / "goi_A1/images" / f"{t}.jpg").read_bytes()).decode() for t in ids}
    guide = md_to_html((ROOT / "docs/N3_DEM_HUONG_DAN_GAN_NHAN.md").read_text(encoding="utf-8"))
    data = dict(people=PEOPLE, orders=orders, fields={k: list(v) for k, v in ANSWER_FIELDS.items()})
    page = (TEMPLATE.replace("__GUIDE__", guide).replace("__DATA__", json.dumps(data, ensure_ascii=False))
            .replace("__IMAGES__", json.dumps(images)))
    out = BASE / "gan_nhan_anh_dem.html"
    out.write_text(page, encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e6:.1f} MB", len(ids), "images")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gán nhãn ảnh ban đêm</title>
<style>
:root{--bg:#0f1420;--panel:#171e2e;--line:#2a3550;--text:#e6eaf3;--sub:#a9b4cc;--acc:#3b82f6;--ok:#22c55e;--warn:#f59e0b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,"Segoe UI",Roboto,sans-serif}
header{display:flex;gap:16px;align-items:center;padding:10px 20px;border-bottom:1px solid var(--line);background:var(--panel);position:sticky;top:0;z-index:5}
header h1{font-size:18px;margin:0;font-weight:650}header .sp{flex:1}
button{font:inherit;color:var(--text);background:#222b40;border:1px solid var(--line);border-radius:7px;padding:7px 14px;cursor:pointer}
button:hover{border-color:#4a5a80}button.primary{background:var(--acc);border-color:var(--acc);color:#fff;font-weight:600}
button:disabled{opacity:.45;cursor:default}
main{max-width:1400px;margin:0 auto;padding:18px 20px}
#start{max-width:760px;margin:40px auto;text-align:center}#start .names{display:flex;gap:12px;justify-content:center;margin:22px 0}
#start .names button{font-size:18px;padding:12px 26px}
.work{display:grid;grid-template-columns:minmax(0,1fr) 400px;gap:20px;align-items:start}
.imgbox{background:#000;border:1px solid var(--line);border-radius:10px;overflow:hidden;position:relative}
.imgbox img{display:block;width:100%;cursor:zoom-in}.imgbox.zoom img{width:auto;max-width:none;cursor:zoom-out}
.imgbox.zoom{overflow:auto;max-height:80vh}
.meta{display:flex;justify-content:space-between;color:var(--sub);font-size:14px;margin:8px 2px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.q{margin-bottom:14px}.q .lbl{font-weight:600;margin-bottom:6px}.q .hint{color:var(--sub);font-size:13px;margin-bottom:6px}
.opts{display:flex;flex-wrap:wrap;gap:6px}.opts button{padding:6px 11px;font-size:14px}
.opts button.on{background:var(--acc);border-color:var(--acc);color:#fff}
textarea{width:100%;min-height:54px;background:#0f1420;color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px;font:inherit;font-size:14px}
.nav{display:flex;gap:8px;margin-top:6px}.nav button{flex:1}
.bar{height:6px;background:#222b40;border-radius:3px;overflow:hidden;margin:4px 0 10px}.bar div{height:100%;background:var(--ok)}
.strip{display:flex;flex-wrap:wrap;gap:4px;margin-top:14px}.strip button{width:34px;padding:4px 0;font-size:12px}
.strip button.done{background:#14532d;border-color:#166534}.strip button.cur{outline:2px solid var(--acc)}
.guide{max-width:900px;margin:0 auto}.guide table{border-collapse:collapse;margin:8px 0 14px;width:100%}
.guide th,.guide td{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top;font-size:15px}
.guide th{background:#1d2539}code{background:#222b40;padding:1px 5px;border-radius:4px;font-size:.92em}
pre{background:#0b0f18;border:1px solid var(--line);padding:10px;border-radius:7px;overflow:auto;font-size:13px}
.note{color:var(--sub);font-size:14px}.warn{color:var(--warn)}kbd{background:#222b40;border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
@media (max-width:1000px){.work{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Gán nhãn ảnh ban đêm</h1><span id="who" class="note"></span><span class="sp"></span>
<button id="bGuide">Hướng dẫn</button><button id="bDl" class="primary" disabled>Tải phiếu CSV</button></header>
<main>
<section id="start"><h2>Bạn là ai?</h2>
<p class="note">Chọn đúng tên của mình. Mỗi người có thứ tự ảnh riêng. Bài làm tự lưu trong trình duyệt của máy này; nếu đóng trang thì lần sau mở lại cùng file, chọn đúng tên và cùng trình duyệt là làm tiếp được.</p>
<div class="names" id="names"></div>
<p class="note">Lần đầu làm: bấm <b>Hướng dẫn</b> ở góc trên và đọc hết trước khi bắt đầu.</p></section>
<section id="work" hidden><div class="work">
<div><div class="imgbox" id="imgbox"><img id="img" alt="ảnh cần chấm"></div>
<div class="meta"><span id="pos"></span><span>Bấm vào ảnh để phóng to · <kbd>←</kbd> <kbd>→</kbd> chuyển ảnh</span></div></div>
<div class="panel"><div class="bar"><div id="prog"></div></div><div id="progtxt" class="note"></div><div id="qs" style="margin-top:12px"></div>
<div class="q"><div class="lbl">Ghi chú (không bắt buộc)</div><textarea id="notes" placeholder="vd: nghi có người bên phải, đường ướt…"></textarea></div>
<div class="nav"><button id="bPrev">← Ảnh trước</button><button id="bNext" class="primary">Ảnh sau →</button></div>
<div class="strip" id="strip"></div></div></div></section>
<section id="guide" class="guide" hidden><p><button id="bBack">← Quay lại</button></p>__GUIDE__<p><button id="bBack2">← Quay lại</button></p></section>
</main>
<script>
const D=__DATA__, IMG=__IMAGES__;
const LABEL={difficulty:"Độ khó để hiểu tình huống",lighting:"Ánh sáng",small_objects:"Xe / người nhỏ hoặc ở xa",occlusion:"Bị che khuất",motion_blur:"Ảnh nhoè"};
const HINT={difficulty:"1 rất dễ · 5 rất khó. Là mức khó NHÌN, không phải mức nguy hiểm.",lighting:"Chói che mất xe/người thì chọn glare.",
 small_objects:"Nhỏ hơn khoảng một đốt ngón tay khi ảnh vừa màn hình.",occlusion:"Tối KHÔNG phải che khuất. Capo xe mình không tính.",motion_blur:"Nhiễu hạt không phải nhoè."};
const VI={good:"good · đủ sáng",low:"low · tối",very_low:"very_low · rất tối",glare:"glare · chói",none:"none · không",some:"some · 1–3",many:"many · ≥4",
 partial:"partial · < một nửa",heavy:"heavy · > một nửa",mild:"mild · hơi nhoè",severe:"severe · nhoè mạnh"};
let who=null, order=[], i=0, A={};
const $=id=>document.getElementById(id), key=()=>"n3night_"+who;
function save(){localStorage.setItem(key(),JSON.stringify({i,A}))}
function done(t){const a=A[t];return a&&Object.keys(D.fields).every(f=>a[f])}
function nDone(){return order.filter(done).length}
function show(id){for(const s of ["start","work","guide"])$(s).hidden=s!==id}
function start(k){who=k;order=D.orders[k];const s=JSON.parse(localStorage.getItem(key())||"{}");A=s.A||{};i=s.i||0;
 $("who").textContent="Người chấm: "+D.people[k];$("bDl").disabled=false;show("work");render()}
function render(){const t=order[i];A[t]=A[t]||{};$("img").src="data:image/jpeg;base64,"+IMG[t];$("imgbox").classList.remove("zoom");
 $("pos").textContent=`Ảnh ${i+1}/${order.length} · mã ${t}`;
 const qs=$("qs");qs.innerHTML="";
 for(const [f,vals] of Object.entries(D.fields)){const q=document.createElement("div");q.className="q";
  q.innerHTML=`<div class="lbl">${LABEL[f]}</div><div class="hint">${HINT[f]}</div>`;const o=document.createElement("div");o.className="opts";
  for(const v of vals){const b=document.createElement("button");b.textContent=VI[v]||v;if(A[t][f]===v)b.className="on";
   b.onclick=()=>{A[t][f]=v;save();render()};o.appendChild(b)}q.appendChild(o);qs.appendChild(q)}
 $("notes").value=A[t].notes||"";const n=nDone();$("prog").style.width=(100*n/order.length)+"%";
 $("progtxt").innerHTML=`Đã chấm đủ <b>${n}/${order.length}</b> ảnh`+(n===order.length?' · <span style="color:var(--ok)">xong, bấm Tải phiếu CSV</span>':"");
 $("bPrev").disabled=i===0;$("bNext").textContent=i===order.length-1?"Ảnh cuối":"Ảnh sau →";$("bNext").disabled=i===order.length-1;
 const st=$("strip");st.innerHTML="";order.forEach((x,j)=>{const b=document.createElement("button");b.textContent=j+1;
  b.className=(done(x)?"done ":"")+(j===i?"cur":"");b.title=x;b.onclick=()=>{i=j;save();render()};st.appendChild(b)})}
$("notes").oninput=e=>{A[order[i]].notes=e.target.value;save()};
$("bPrev").onclick=()=>{if(i>0){i--;save();render()}};$("bNext").onclick=()=>{if(i<order.length-1){i++;save();render()}};
$("imgbox").onclick=()=>$("imgbox").classList.toggle("zoom");
document.addEventListener("keydown",e=>{if($("work").hidden||e.target.tagName==="TEXTAREA")return;
 if(e.key==="ArrowRight")$("bNext").click();if(e.key==="ArrowLeft")$("bPrev").click()});
$("bGuide").onclick=()=>{show("guide");scrollTo(0,0)};$("bBack").onclick=$("bBack2").onclick=()=>show(who?"work":"start");
for(const [k,name] of Object.entries(D.people)){const b=document.createElement("button");b.textContent=name;b.onclick=()=>start(k);$("names").appendChild(b)}
$("bDl").onclick=()=>{const miss=order.filter(t=>!done(t)).length;
 if(miss&&!confirm(`Còn ${miss} ảnh chưa chấm đủ 5 mục. Vẫn tải phiếu (bản nháp)?`))return;
 const F=Object.keys(D.fields),q=s=>/[",\n]/.test(s)?'"'+s.replace(/"/g,'""')+'"':s;
 const rows=[["order","task_id",...F,"notes"].join(",")].concat(order.map((t,j)=>[j+1,t,...F.map(f=>(A[t]||{})[f]||""),q((A[t]||{}).notes||"")].join(",")));
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["﻿"+rows.join("\n")+"\n"],{type:"text/csv"}));
 a.download=`phieu_${who}.csv`;a.click()};
</script></body></html>
"""

if __name__ == "__main__":
    main()
