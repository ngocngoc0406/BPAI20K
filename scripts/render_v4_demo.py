"""Render the SafeDrive V4 demo videos (v4.0-final: frozen v3 model + APPROACHING stabilizer), DEV Nexar videos only.

    python scripts/render_v4_demo.py [out_dir]     (default: reports/)

Writes demo_v4_00071.mp4 (collision warned in time), demo_v4_00947.mp4 (collision missed), demo_v4_01815.mp4 (normal driving) and
demo_v4_tong_hop.mp4 (all three with Vietnamese title cards). FrameStudy.check_dev refuses held-out ids. The dev videos are in the
v3 training data: the clips illustrate the product, they are not an evaluation.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from safedrive_v4.n3_07a.data import FrameStudy, source_frame_index
from safedrive_v4.pipeline import V3ReadOnlyModel, V4Pipeline
from safedrive_v4.scene_graph.builder import video_steps
from safedrive_v4.uncertainty.input_quality import replay_quality
from src.features.motion_features import MOTION_FEATURES

RISK_REL = ("APPROACHING", "CUTTING_IN", "CROSSING_PATH", "POTENTIAL_CONFLICT")
LEVEL_COL = {"LOW": (80, 190, 80), "MODERATE": (0, 150, 255), "HIGH": (40, 40, 230),
             "INSUFFICIENT_EVIDENCE": (150, 150, 150), "DEGRADED_INPUT": (70, 70, 70)}
LEVEL_TXT = {"LOW": "RỦI RO THẤP", "MODERATE": "RỦI RO VỪA", "HIGH": "RỦI RO CAO",
             "INSUFFICIENT_EVIDENCE": "THIẾU BẰNG CHỨNG", "DEGRADED_INPUT": "ĐẦU VÀO KÉM"}
W, TOP, BOT = 960, 64, 70
FPS = 15         # all 30 fps source frames written at 15 fps = smooth slow motion 0.5x
F = cv2.FONT_HERSHEY_SIMPLEX


def run(st, pipe, v):
    feat = st.feats(v)
    pipe.reset()
    bi = MOTION_FEATURES.index("brightness")
    rows, frozen, prev = [], 0, None
    for s, t, dets, M, scene in video_steps(feat):
        dm = float(np.abs(feat.diff[s]).mean()) if feat.diff is not None else None
        frozen = frozen + 1 if (dm is not None and s > 0 and dm < 1e-6) else 0
        q = replay_quality(float(feat.motion[s, bi]), dm, frozen)
        row, _, snap, _ = pipe.step(s, t, dets, M, scene, lambda x: pipe._v3_window(feat, x), v, q, False, prev)
        prev = row["level"]
        risk = {}
        for e in snap.edges:
            if e.relation_type in RISK_REL:
                for nid in (e.source_node, e.target_node):
                    if nid.startswith("obj:"):
                        risk.setdefault(nid, []).append(e.relation_type)
        boxes = []
        for n in snap.nodes.values():
            if n.bounding_box is not None:
                boxes.append((n.node_id, n.node_type, n.object_id, n.bounding_box, n.visibility_status, n.tau_s))
        row.update(boxes=boxes, risk=risk)
        rows.append(row)
    return feat, rows


def put(img, txt, org, scale, col, th=1):
    cv2.putText(img, txt, org, F, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, F, scale, col, th, cv2.LINE_AA)


def render(st, pipe, v, t0, t1, sinks, note):
    feat, rows = run(st, pipe, v)
    rec = st.recs[v]
    sfps = float(feat.meta.get("source_fps") or 30.0)
    start = float(feat.meta.get("start_s") or 0.0)
    cap = cv2.VideoCapture(str(rec.path))
    sel = [r for r in rows if t0 <= r["t"] <= t1]
    fr0 = cap.read()[1]
    H = int(round(fr0.shape[0] * W / fr0.shape[1]))
    ta, tb = sel[0]["t"], sel[-1]["t"]
    xof = lambda t: int(10 + (W - 20) * (t - ta) / max(tb - ta, 1e-6))
    first_alarm = next((r["t"] for r in rows if r["level"] in ("MODERATE", "HIGH")), None)
    by_step = {r["step"]: r for r in rows}
    i0 = source_frame_index(sel[0]["step"], sfps, feat.fps, start)
    i1 = source_frame_index(sel[-1]["step"], sfps, feat.fps, start)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i0)
    for i in range(i0, i1 + 1):                      # every source frame (30 fps), not only the 10 Hz pipeline steps
        ok, fr = cap.read()
        if not ok:
            break
        tf = i / sfps
        k = max(sel[0]["step"], min(sel[-1]["step"], int(np.floor((tf - start) * feat.fps + 1e-6))))
        r, rn = by_step[k], by_step.get(k + 1)
        al = min(max((tf - start) * feat.fps - k, 0.0), 1.0)
        nxt = {bx[0]: bx[3] for bx in rn["boxes"]} if rn else {}
        # display-only interpolation of the boxes between two pipeline steps (the analysis itself is unchanged)
        r = {**r, "boxes": [(nid, nt, oid, tuple((1 - al) * x + al * y for x, y in zip(bb, nxt[nid])) if nid in nxt else bb, vis, tau)
                            for nid, nt, oid, bb, vis, tau in r["boxes"]]}
        fr = cv2.resize(fr, (W, H))
        cv2.rectangle(fr, (int(0.3 * W), int(0.35 * H)), (int(0.7 * W), H - 1), (255, 160, 80), 1)   # driving corridor
        rk = sorted((bx for bx in r["boxes"] if bx[0] in r["risk"]),
                    key=lambda bx: (bx[5] if bx[5] is not None else 1e9, -(bx[3][2] - bx[3][0]) * (bx[3][3] - bx[3][1])))
        top2 = {bx[0] for bx in rk[:2]}
        for nid, ntype, oid, (a, b, c, d), vis, tau in r["boxes"]:
            rel = r["risk"].get(nid)
            col = (40, 40, 230) if rel else ((0, 200, 255) if vis != "visible" else (60, 220, 60))
            p1, p2 = (int(a * W), int(b * H)), (int(c * W), int(d * H))
            cv2.rectangle(fr, p1, p2, col, 3 if rel else 2)
            lab = f"{ntype} #{oid}"
            if rel and nid in top2:
                lab += " " + "/".join(sorted(set(rel)))
                if tau is not None and "APPROACHING" in rel:
                    lab += f" tau={tau:.1f}s"
            tw = cv2.getTextSize(lab, F, 0.5, 1)[0][0]
            put(fr, lab, (min(p1[0], W - tw - 4), max(14, p1[1] - 5)), 0.5, col)
        canvas = np.zeros((TOP + H + BOT, W, 3), np.uint8)
        canvas[TOP:TOP + H] = fr
        lc = LEVEL_COL.get(r["level"], (150, 150, 150))
        canvas[:TOP] = (30, 30, 30)
        cv2.rectangle(canvas, (10, 10), (330, TOP - 10), lc, -1)
        txt = [((20, 18), LEVEL_TXT.get(r["level"], r["level"]), FB(26), (255, 255, 255)),
               ((345, 10), f"t = {r['t']:4.1f} s    xác suất rủi ro p = {r['p']:.2f}    độ tin cậy nhận thức = {r['reliability']:.2f}",
                FR(18), (235, 235, 235)),
               ((345, 36), f"SafeDrive AI V4  |  video dev Nexar {v}  |  {note}  |  chậm 0.5x", FR(16), (175, 175, 175))]
        if rec.time_of_event and r["t"] >= rec.time_of_event:
            txt.append(((W - 330, TOP + 12), "VA CHẠM (thời điểm nhãn gốc)", FB(22), (255, 255, 255)))
        if first_alarm is not None and r["t"] >= first_alarm and rec.time_of_event:
            txt.append(((12, TOP + H - 36), f"Cảnh báo đầu tiên: {rec.time_of_event - first_alarm:.1f} s trước va chạm", FB(22),
                        (255, 220, 0)))
        y0 = TOP + H
        canvas[y0:] = (25, 25, 25)
        for q in sel:                                    # level strip + probability curve
            x = xof(q["t"])
            cv2.line(canvas, (x, y0 + 44), (x, y0 + 60), LEVEL_COL.get(q["level"], (150, 150, 150)), 3)
        pts = np.array([[xof(q["t"]), int(y0 + 40 - 32 * q["p"])] for q in sel], np.int32)
        cv2.polylines(canvas, [pts], False, (200, 200, 200), 1, cv2.LINE_AA)
        txt.append(((12, y0 + 4), "p rủi ro  |  dải màu: mức cảnh báo  |  vạch trắng: va chạm", FR(13), (190, 190, 190)))
        if rec.time_of_event and ta <= rec.time_of_event <= tb:
            xe = xof(rec.time_of_event)
            cv2.line(canvas, (xe, y0 + 4), (xe, y0 + 64), (255, 255, 255), 2)
        xc = xof(tf)
        cv2.line(canvas, (xc, y0 + 2), (xc, y0 + 66), (0, 220, 255), 1)
        canvas = pil_text(canvas, txt)
        for k in sinks:
            k.send(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    cap.release()
    return first_alarm



def FR(n):
    return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", n)


def FB(n):
    return ImageFont.truetype(r"C:\Windows\Fonts\arialbd.ttf", n)


def pil_text(bgr, items):
    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    for xy, t, f, col in items:
        d.text(xy, t, font=f, fill=col, stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def card(lines, size, seconds, sinks):
    im = Image.new("RGB", size, (18, 18, 22))
    d = ImageDraw.Draw(im)
    tot = sum(f.size + 18 for _, f, _ in lines)
    y = (size[1] - tot) // 2
    for t, f, col in lines:
        w = d.textlength(t, font=f)
        d.text(((size[0] - w) // 2, y), t, font=f, fill=col)
        y += f.size + 18
    a = np.array(im)
    for _ in range(int(FPS * seconds)):
        for k in sinks:
            k.send(a)


def writer(path, size):
    g = imageio_ffmpeg.write_frames(path, size, fps=FPS, codec="libx264", quality=7, pix_fmt_out="yuv420p", macro_block_size=2)
    g.send(None)
    return g


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "reports"
    st = FrameStudy()
    pipe = V4Pipeline(V3ReadOnlyModel())
    assert pipe.stab is not None, "APPROACHING stabilizer must be on"
    clips = [("00071", None, "va chạm: cảnh báo kịp thời", "Tình huống 1: va chạm được cảnh báo trước"),
             ("00947", None, "va chạm: bị bỏ sót (giới hạn)", "Tình huống 2: va chạm bị bỏ sót (giới hạn của hệ thống)"),
             ("01815", (5.0, 25.0), "lái bình thường: không báo động giả", "Tình huống 3: lái xe bình thường")]
    cap = cv2.VideoCapture(str(st.recs["00071"].path)); fr0 = cap.read()[1]; cap.release()
    size = (W, TOP + int(round(fr0.shape[0] * W / fr0.shape[1])) + BOT)
    full = writer(os.path.join(out, "demo_v4_tong_hop.mp4"), size)
    card([("SafeDrive AI V4", FB(46), (255, 255, 255)),
          ("Trợ lý an toàn lái xe từ camera hành trình: scene graph, suy luận bất định, cảnh báo sớm", FR(20), (210, 210, 210)),
          ("Bản v4.0-final: mô hình v3 đóng băng + bộ ổn định APPROACHING", FR(20), (210, 210, 210)),
          ("Chỉ dùng video dev của Nexar (không dùng held-out). Nguyên mẫu nghiên cứu, không điều khiển xe.", FR(17), (255, 200, 80))],
         size, 4.0, [full])
    for v, win, note, title in clips:
        st.check_dev(v)                                  # raises for held-out ids
        rec = st.recs[v]
        if win is None:
            win = (max(0.0, rec.time_of_event - 14.0), rec.time_of_event + 4.0)
        card([(title, FB(30), (255, 255, 255)), (f"Video dev Nexar {v}  ·  đoạn {win[0]:.1f}–{win[1]:.1f} s", FR(20), (200, 200, 200))],
             size, 2.5, [full])
        one = writer(os.path.join(out, f"demo_v4_{v}.mp4"), size)
        fa = render(st, pipe, v, win[0], win[1], [one, full], note)
        one.close()
        print(v, note, "event", rec.time_of_event, "first alarm", fa, flush=True)
    card([("Ghi chú", FB(32), (255, 255, 255)),
          ("Khung đỏ: vật thể có quan hệ rủi ro trong scene graph (APPROACHING, CUTTING_IN, ...)", FR(19), (215, 215, 215)),
          ("Khung xanh: vật thể bình thường · khung vàng: bị che / mới xuất hiện · khung xanh nhạt: hành lang lái", FR(19), (215, 215, 215)),
          ("Video dev này nằm trong dữ liệu huấn luyện của mô hình v3, nên chỉ để minh hoạ, không phải để đánh giá.", FR(19), (255, 200, 80)),
          ("Số liệu đánh giá chính thức: xem bài báo và docs/.", FR(19), (215, 215, 215))],
         size, 6.0, [full])
    full.close()
