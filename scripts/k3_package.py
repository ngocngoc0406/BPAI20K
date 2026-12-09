"""N3-07A step 5 (K3): build two INDEPENDENT blind annotator packages, A and B.

  python -m scripts.k3_package

Output (git-ignored): data/n3_k3/goi_A/ and goi_B/, plus goi_A.zip / goi_B.zip. Each package contains
  gan_nhan_K3.html  offline tool: guideline + illustrated examples + one clip at a time + answer buttons; autosave in the browser;
                    "Tải phiếu" downloads phieu_K3_<A|B>.csv in exactly the annotator_sheet.csv format
  clips/            the 200 blind clips (hashed names; the frame to judge has a red border)
  phieu_K3_<X>.csv  empty sheet (same rows as data/n3_k3/annotator_sheet.csv, shuffled per annotator)
Nothing in a package reveals K2 groups, model / uncertainty scores, the selection strategy or source video ids: this is asserted.
Example images come from dev videos that are NOT in the K3 batch.
"""
import base64
import csv
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from safedrive_v4.n3_ext.k3_validation import ANSWER_FIELDS, SHEET_COLUMNS  # noqa: E402

K3 = ROOT / "data/n3_k3"
LABELS_VI = {
    "difficulty": {"1": "1 · rất dễ", "2": "2 · dễ", "3": "3 · trung bình", "4": "4 · khó", "5": "5 · rất khó"},
    "lighting": {"good": "tốt", "low": "thiếu sáng", "very_low": "rất tối", "glare": "chói / lóa"},
    "small_objects": {"none": "không có", "some": "vài vật", "many": "nhiều vật"},
    "occlusion": {"none": "không", "partial": "một phần", "heavy": "nặng"},
    "motion_blur": {"none": "không", "mild": "nhẹ", "severe": "nặng"},
}
FIELD_VI = {"difficulty": "Độ khó để hiểu tình huống giao thông ở khung viền đỏ", "lighting": "Ánh sáng",
            "small_objects": "Xe / người nhỏ hoặc ở xa", "occlusion": "Bị che khuất", "motion_blur": "Ảnh nhoè"}
GUIDE = """
<h2>Hướng dẫn (đọc trước khi làm)</h2>
<p>Mỗi clip dài khoảng 3,5 giây. Clip chạy tới <b>khung có viền đỏ</b> thì còn khoảng 0,5 giây. Bạn đánh giá <b>khung viền đỏ</b>:
nếu là người lái xe đang nhìn cảnh đó, bạn hiểu được tình huống giao thông dễ hay khó? (Có những ai, ở đâu, đang đi về đâu.)</p>
<ul>
<li><b>Độ khó 1–5</b>: 1 = nhìn là hiểu ngay; 3 = phải nhìn kỹ; 5 = gần như không biết chuyện gì đang xảy ra (quá tối, quá nhoè,
vật quá nhỏ hoặc bị che).</li>
<li><b>Ánh sáng</b>: tốt / thiếu sáng / rất tối / chói (đèn pha, mặt trời chiếu thẳng).</li>
<li><b>Xe / người nhỏ hoặc ở xa</b>: có vật nào chỉ chiếm một góc rất nhỏ trong ảnh mà vẫn quan trọng không.</li>
<li><b>Che khuất</b>: vật quan trọng bị xe khác, cột, mưa trên kính... che bao nhiêu.</li>
<li><b>Nhoè</b>: ảnh bị mờ do chuyển động hay rung.</li>
</ul>
<p><b>Quy tắc:</b> làm một mình, không trao đổi với người khác. Không có đáp án đúng/sai, hãy chọn theo cảm nhận của bạn. Có thể xem lại clip
nhiều lần. Không chắc thì ghi vào ô ghi chú. Câu trả lời tự lưu trong trình duyệt này; làm xong bấm <b>Tải phiếu</b> và gửi tệp CSV cho
điều phối viên.</p>
"""


def examples():
    """Three illustrative frames (good / low / very low light) from dev videos outside the K3 batch."""
    import cv2
    from compare_y11m_v3 import make_study
    key = json.loads((K3 / "coordinator/coordinator_key.json").read_text(encoding="utf-8"))["tasks"]
    used = {v["video_id"] for v in key.values()}
    st = make_study("data/processed/features")
    assert not st.test and not st.test_ext
    from src.features.motion_features import MOTION_FEATURES as MF
    bi = MF.index("brightness")
    cand = []
    for v in sorted(st.dev):
        if v in used:
            continue
        f = st.feats[v]
        cand.append((float(np.median(f.motion[:, bi])), v))
    cand.sort()
    picks = {"Ánh sáng tốt (ban ngày)": cand[int(len(cand) * 0.7)][1], "Thiếu sáng (chạng vạng)": cand[int(len(cand) * 0.05)][1],
             "Rất tối (ban đêm)": cand[2][1]}
    out = []
    for title, v in picks.items():
        cap = cv2.VideoCapture(str(st.recs[v].path))
        cap.set(cv2.CAP_PROP_POS_MSEC, 10_000)
        ok, fr = cap.read()
        cap.release()
        if ok:
            fr = cv2.resize(fr, (480, 270))
            b64 = base64.b64encode(cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
            out.append((title, b64))
    return out


def tool_html(who, rows, ex):
    ex_html = "".join(f'<figure><img src="data:image/jpeg;base64,{b}"><figcaption>{html.escape(t)}</figcaption></figure>' for t, b in ex)
    data = json.dumps({"who": who, "rows": rows, "fields": {k: list(v) for k, v in ANSWER_FIELDS.items()},
                       "labels": LABELS_VI, "names": FIELD_VI, "columns": SHEET_COLUMNS}, ensure_ascii=False)
    return f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Gán nhãn K3 · người {who}</title>
<style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d2330}}
header{{background:#1d2330;color:#fff;padding:10px 18px;display:flex;gap:16px;align-items:center}}
main{{display:grid;grid-template-columns:1fr 430px;gap:16px;padding:16px}}
video{{width:100%;background:#000;border-radius:6px}} .card{{background:#fff;border-radius:8px;padding:14px;box-shadow:0 1px 3px #0002}}
.opts button{{margin:3px;padding:7px 11px;border:1px solid #9aa3b5;background:#fff;border-radius:5px;cursor:pointer;font-size:14px}}
.opts button.on{{background:#2457c5;color:#fff;border-color:#2457c5}} h3{{margin:12px 0 4px;font-size:15px}}
.nav button{{padding:8px 14px;margin-right:6px;font-size:14px}} progress{{width:220px}} figure{{display:inline-block;margin:6px}}
figure img{{width:220px;border-radius:4px}} figcaption{{font-size:13px;text-align:center}} textarea{{width:100%;height:50px}}
#guide{{max-width:1000px;margin:16px auto}} .done{{color:#1a7f37;font-weight:600}}
</style></head><body>
<header><b>Gán nhãn K3 · người {who}</b><span id="pos"></span><progress id="prog" max="1" value="0"></progress><span id="cnt"></span>
<button onclick="toggleGuide()">Hướng dẫn</button><button onclick="download()">Tải phiếu</button></header>
<div id="guide" class="card">{GUIDE}<h3>Ví dụ ánh sáng (không thuộc bộ 200 clip)</h3>{ex_html}
<p><button onclick="toggleGuide()">Bắt đầu / tiếp tục</button></p></div>
<main id="work" style="display:none"><div class="card"><video id="vid" controls autoplay muted playsinline></video>
<div class="nav" style="margin-top:8px"><button onclick="go(-1)">← Trước</button><button onclick="replay()">Xem lại</button>
<button onclick="go(1)">Sau →</button><button onclick="nextTodo()">Clip chưa làm tiếp theo</button></div></div>
<div class="card" id="form"></div></main>
<script>
const D={data}; const KEY="k3_"+D.who; let st=JSON.parse(localStorage.getItem(KEY)||"{{}}"); let i=0;
function save(){{localStorage.setItem(KEY,JSON.stringify(st))}}
function complete(t){{const a=st[t]||{{}};return Object.keys(D.fields).every(f=>a[f])}}
function render(){{const r=D.rows[i];const a=st[r.task_id]||{{}};const v=document.getElementById('vid');
 if(v.dataset.t!==r.task_id){{v.src="clips/"+r.task_id+".mp4";v.dataset.t=r.task_id}}
 let h=`<div>Mã nhiệm vụ <code>${{r.task_id}}</code> ${{complete(r.task_id)?'<span class=done>✓ đã xong</span>':''}}</div>`;
 for(const f in D.fields){{h+=`<h3>${{D.names[f]}}</h3><div class=opts>`;for(const o of D.fields[f]){{h+=`<button class="${{a[f]===o?'on':''}}" onclick="pick('${{f}}','${{o}}')">${{D.labels[f][o]}}</button>`}}h+='</div>'}}
 h+=`<h3>Ghi chú (không bắt buộc)</h3><textarea oninput="note(this.value)">${{(a.notes||'').replace(/</g,'&lt;')}}</textarea>`;
 document.getElementById('form').innerHTML=h; const n=D.rows.filter(r=>complete(r.task_id)).length;
 document.getElementById('pos').textContent=`Clip ${{i+1}}/${{D.rows.length}}`; document.getElementById('cnt').textContent=`${{n}} đã xong`;
 document.getElementById('prog').value=n/D.rows.length}}
function pick(f,o){{const t=D.rows[i].task_id;st[t]=st[t]||{{}};st[t][f]=o;save();render();if(complete(t))setTimeout(nextTodo,250)}}
function note(x){{const t=D.rows[i].task_id;st[t]=st[t]||{{}};st[t].notes=x;save()}}
function go(d){{i=Math.min(Math.max(i+d,0),D.rows.length-1);render()}}
function nextTodo(){{for(let k=1;k<=D.rows.length;k++){{const j=(i+k)%D.rows.length;if(!complete(D.rows[j].task_id)){{i=j;render();return}}}}alert('Đã làm xong tất cả. Bấm "Tải phiếu".')}}
function replay(){{const v=document.getElementById('vid');v.currentTime=0;v.play()}}
function toggleGuide(){{const g=document.getElementById('guide'),w=document.getElementById('work');const s=g.style.display!=='none';g.style.display=s?'none':'block';w.style.display=s?'grid':'none';render()}}
function csvq(x){{x=String(x??'');return /[",\\n]/.test(x)?'"'+x.replace(/"/g,'""')+'"':x}}
function download(){{const lines=[D.columns.join(',')];for(const r of D.rows){{const a=st[r.task_id]||{{}};lines.push(D.columns.map(c=>csvq(c in D.fields||c==='notes'?(a[c]||''):r[c])).join(','))}}
 const b=new Blob([lines.join('\\n')+'\\n'],{{type:'text/csv'}});const u=URL.createObjectURL(b);const l=document.createElement('a');l.href=u;l.download='phieu_K3_'+D.who+'.csv';l.click()}}
</script></body></html>"""


def main():
    with open(K3 / "annotator_sheet.csv", encoding="utf-8") as fh:
        base = list(csv.DictReader(fh))
    key = json.loads((K3 / "coordinator/coordinator_key.json").read_text(encoding="utf-8"))["tasks"]
    assert {r["task_id"] for r in base} == set(key), "sheet and key disagree"
    ex = examples()
    for who, seed in (("A", 101), ("B", 202)):
        d = K3 / f"goi_{who}"
        (d / "clips").mkdir(parents=True, exist_ok=True)
        rows = [dict(r) for r in base]
        np.random.default_rng(seed).shuffle(rows)
        for r in rows:
            for k in (*ANSWER_FIELDS, "notes"):
                r[k] = ""
            src = K3 / "clips" / f"{r['task_id']}.mp4"
            dst = d / "clips" / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
        with open(d / f"phieu_K3_{who}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, SHEET_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        page = tool_html(who, rows, ex)
        (d / "gan_nhan_K3.html").write_text(page, encoding="utf-8")
        # blindness: no coordinator information may appear in what the annotator receives
        blob = page + (d / f"phieu_K3_{who}.csv").read_text(encoding="utf-8")
        for t, v in key.items():
            assert v["video_id"] not in blob and v["frame_id"] not in blob, "source id leaked into the package"
        payload = json.dumps(rows).lower()
        for word in ("hard", "k2", "small_far", "uncertain", "entropy", "score", "strategy", "top-p", "risk", "frame_id", "video_id"):
            assert word not in payload, f"{word} leaked into the annotator data"
        assert not any(set(r) - set(SHEET_COLUMNS) for r in rows)
        shutil.make_archive(str(K3 / f"goi_{who}"), "zip", d)
        print(f"goi_{who}: {len(rows)} clips, zip {round((K3 / f'goi_{who}.zip').stat().st_size / 1e6)} MB")


if __name__ == "__main__":
    main()
