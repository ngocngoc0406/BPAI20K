"""v4 Live Driving Assistant: camera (opened ONLY when the user presses Start) or a demo video played in real time.

Per 10 Hz step: v3 LiveEngine (frozen v3 perception + prediction, read-only; ego motion switched on for the scene graph only,
which the v3 model ignores) -> v4 scene graph + uncertainty-aware reasoning -> input-quality monitor -> 5-state warning policy
-> evidence trace -> event recording (v3 EventRecorder: 5 s pre / 5 s post clip) into the encrypted v4 event store.
The warning path never waits for drawing or explanations; SHAP is skipped live (no per-step model matrix); traces store the
graph / KG evidence and the v3 probability.
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

from safedrive_v4.event_memory.store import EventStore, V4Event, auto_category, new_event_id
from safedrive_v4.uncertainty.input_quality import InputQualityMonitor


def _engine_cls():
    from src.live.engine import LiveEngine

    class V4LiveEngine(LiveEngine):
        """Frozen v3 engine; the only difference is that ego motion is also estimated (input of the v4 scene graph)."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.needs_ego = True
    return V4LiveEngine


class _PausableSource:
    """Display / control wrapper: while paused, reading blocks (a video file resumes where it stopped instead of skipping ahead).
    Analysis, model and warning policy are untouched; the 1 s stream-gap rule of the loop resets track history after a pause."""

    def __init__(self, src, flag: threading.Event):
        self._src, self._flag = src, flag

    def __getattr__(self, name):
        return getattr(self._src, name)

    def read(self):
        if self._flag.is_set():
            t0 = time.time()
            while self._flag.is_set():
                time.sleep(0.05)
            if hasattr(self._src, "t0"):              # VideoFileSource real-time pacing: shift by the paused time
                self._src.t0 += time.time() - t0
        return self._src.read()


class V4LiveController:
    def __init__(self, store: EventStore | None = None):
        self.store = store or EventStore()
        self.lock = threading.Lock()
        self.state: dict = {"status": "stopped"}
        self.frame: np.ndarray | None = None
        self._stop = threading.Event()
        self._th: threading.Thread | None = None
        self.timeline: list[dict] = []
        self.events: list[V4Event] = []
        self._cap = None                 # capture thread of the running session (display only reads its newest frame)
        self._overlay = None             # (rows, v3 level, risk score, p, t, width) of the last processed step
        self._srv = None
        self._pause = threading.Event()

    @property
    def running(self) -> bool:
        return self._th is not None and self._th.is_alive()

    def start(self, source, model_dir: str = "models/safedrive_v3", trip_name: str = "live", data_kind: str = "live_camera_test"):
        if self.running:
            return
        self._stop.clear()
        self._pause.clear()
        self.timeline, self.events = [], []
        self._th = threading.Thread(target=self._run, args=(source, model_dir, trip_name, data_kind), daemon=True, name="v4-live")
        self._th.start()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    def pause(self) -> None:
        """Video files only (the page hides the button for cameras: a camera scene keeps moving while paused)."""
        if self.running:
            self._pause.set()

    def resume(self) -> None:
        self._pause.clear()

    def stop(self) -> dict:
        self._pause.clear()
        self._stop.set()
        if self._th:
            self._th.join(timeout=30)
        return dict(self.state)

    def snapshot(self) -> tuple[dict, np.ndarray | None]:
        with self.lock:
            return dict(self.state), None if self.frame is None else self.frame.copy()

    def _run(self, source, model_dir, trip_name, data_kind):
        from safedrive_v4.app.core import TripStore
        from safedrive_v4.pipeline import V3ReadOnlyModel, V4Pipeline
        from src.features.ego_motion import EGO_LAYOUT
        from src.features.motion_features import MOTION_FEATURES
        from src.live.recorder import EventRecorder, RecorderConfig
        from src.preprocessing.frame_extractor import resize_width
        from src.visualization.overlay import draw_frame
        try:
            self.state = {"status": "starting"}
            eng = _engine_cls()(model_dir)
            pipe = V4Pipeline(V3ReadOnlyModel(model_dir))
            qm = InputQualityMonitor()
            from src.live.sources import CameraSource
            is_camera = isinstance(source, CameraSource)
            allowed = self.store.camera_clips_allowed if is_camera else self.store.clips_allowed
            rec = EventRecorder(RecorderConfig(), root=self.store.root / "live_tmp") if allowed else None
            from src.live.capture import CaptureThread
            cap = CaptureThread(_PausableSource(source, self._pause))   # v3 capture thread: newest frame only, reconnect / end-of-video handling
            cap.start()
            self._cap = cap
            ts = TripStore(self.store)
            trip_id = ts.new_id(trip_name)
            cols = {n: MOTION_FEATURES.index(n) for n in ("flow_mag_mean", "flow_dx_median", "brightness", "mean_det_conf")}
            fps_hist: deque = deque(maxlen=30)
            hist_p: list = []                       # (t, p) of the last 30 s, for the risk chart on the page
            last_level, active, traces = None, None, []
            rep_tracks, rep_H, rep_scene = [], [], []   # exact replay of the scene graph later (bounded by the session length)
            t_prev = time.time()
            period = 1.0 / eng.fps
            next_t, last_id, last_wall = time.time(), None, None
            pause_t0, pauses = None, []                              # (wall time the pause ended, paused seconds)
            while not self._stop.is_set():
                if self._pause.is_set():                              # paused by the user: nothing is analysed
                    pause_t0 = pause_t0 or time.time()
                    with self.lock:
                        self.state["status"] = "paused"
                    time.sleep(0.05)
                    next_t = time.time()
                    continue
                if pause_t0 is not None:                              # a user pause is not a stream gap: the paused video
                    pauses.append((time.time(), time.time() - pause_t0))  # resumes on its next frame -> history stays valid
                    pause_t0 = None
                st_ = cap.stats.state
                if st_ == "failed":
                    with self.lock:
                        self.state.update(status=f"camera failed: {cap.stats.error}", level="DEGRADED_INPUT")
                    break
                item = cap.latest()
                if st_ == "ended" and item is not None and item[0] == last_id:
                    break                                             # end of the demo video
                now = time.time()
                if now < next_t:                                      # 10 Hz grid: the models assume 0.1 s steps
                    time.sleep(min(next_t - now, 0.01))
                    continue
                if item is None or item[0] == last_id:
                    q = qm.update(None, now)
                    if last_wall is not None and now - last_wall > 1.0:
                        with self.lock:
                            self.state.update(status="no new frames", level="DEGRADED_INPUT", input_reasons=q.reasons)
                    time.sleep(0.003)
                    continue
                next_t = max(next_t + period, now)
                fid, t_cap, frame = item
                t_cap -= sum(d for end, d in pauses if t_cap >= end)  # capture clock without the user's pauses
                if last_wall is not None and t_cap - last_wall > 1.0:
                    eng.reset()                                       # stream gap: track history no longer valid
                    pipe.reset()
                last_id, last_wall = fid, t_cap
                q = qm.update(frame, t_cap)
                res = eng.process(frame, t_cap)
                rows = res.rows if res.rows is not None else np.zeros((0, 8), np.float32)
                ego = eng.buf["ego"][-1] if eng.buf["ego"] and eng.buf["ego"][-1] is not None else None
                M = None if ego is None else np.asarray(ego[EGO_LAYOUT["H"]], float).reshape(3, 3)
                mot = eng.buf["motion"][-1]
                scene = {n: float(mot[i]) for n, i in cols.items()}
                rep_tracks.append(rows), rep_H.append(np.eye(3).ravel() if M is None else M.ravel()), rep_scene.append([scene[k] for k in cols])
                row, tr, snap, ures = pipe.step(res.step, res.t, rows[:, 1:8], M, scene, None, f"live:{trip_id}", q, True, last_level,
                                                p_external=(float(res.p), float(res.mutual_info)))
                last_level = row["level"]
                if tr is not None:
                    traces.append(tr)
                if rec is not None:
                    rec.push(res.t, res.frame)
                # event episodes (MODERATE / HIGH)
                if row["level"] in ("MODERATE", "HIGH"):
                    if active is None:
                        active = V4Event(new_event_id(), trip_id, f"live:{getattr(source, 'key', 'source')}", "risk_event", res.t, res.t, res.t,
                                         row["level"], row["p"], row["kg_risk_expectation"], row["reliability"], row["cautious"], [], [],
                                         trace_file=tr.event_id if tr else None)
                        if rec is not None:
                            from src.live.recorder import new_event
                            active._rec = rec.trigger(new_event(trip_id, "warning_event", res.t, res, "v3", "balanced"))
                    active.t_end = res.t
                    if row["p"] > active.p_peak:
                        active.p_peak, active.t_peak = row["p"], res.t
                    active.level_peak = "HIGH" if "HIGH" in (active.level_peak, row["level"]) else "MODERATE"
                    active.kg_evidence_peak = max(active.kg_evidence_peak, row["kg_risk_expectation"])
                    active.reliability_min = min(active.reliability_min, row["reliability"])
                    active.cautious = active.cautious or row["cautious"]
                    if tr:
                        active.track_ids = sorted(set(active.track_ids) | set(tr.track_ids))
                        active.explanation += [" -> ".join(p) for p in tr.kg_paths][:3]
                elif active is not None:
                    active.category_auto = auto_category(active.level_peak, active.cautious, active.kg_evidence_peak)
                    self._close(active)
                    active = None
                self.timeline.append(row)
                hist_p.append((round(float(res.t), 2), round(float(row["p"]), 4)))
                hist_p = [x for x in hist_p if x[0] >= res.t - 30.0]
                fps_hist.append(now - t_prev)
                t_prev = now
                with self.lock:
                    self.frame = draw_frame(resize_width(frame, eng.width), rows)   # boxes only (no English header)
                    self._overlay = (rows, eng.last["level"], eng.last["risk_score"], eng.last["p"], res.t, eng.width)
                    self.state = {"status": "running", "t": res.t, "level": row["level"], "cautious": row["cautious"], "p": row["p"],
                                  "reliability": row["reliability"], "kg_evidence": row["kg_risk_expectation"],
                                  "input_reasons": q.reasons, "input_degraded": q.degraded, "fps": 1.0 / max(np.median(fps_hist), 1e-6),
                                  "latency_ms": {**{k: round(v, 1) for k, v in res.timings_ms.items()},
                                                 "v4_graph_reasoning": round(pipe.latency["graph"][-1] + pipe.latency["reasoning"][-1], 2)},
                                  "n_objects": int(res.n_objects), "events": len(self.events), "trip_id": trip_id,
                                  "explanation": [" -> ".join(p) for p in (tr.kg_paths if tr else [])][:2] or self.state.get("explanation", []),
                                  "mi": float(res.mutual_info), "thr_moderate": pipe.policy.mod, "thr_high": pipe.policy.high,
                                  "history": hist_p.copy()}
            if active is not None:
                active.category_auto = auto_category(active.level_peak, active.cautious, active.kg_evidence_peak)
                self._close(active)
            if rec is not None:
                rec.flush()
                self._attach_clips(rec)
            else:
                for ev in self.events:
                    self.store.attach_clip(self.store.get(ev.event_id), None,
                                           "not saved: live-camera clips are only written to an encrypted store")
            cap.stop()
            self._cap = None
            meta = {"name": trip_name, "source": f"live:{getattr(source, 'key', 'source')}", "data_kind": data_kind,
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "duration_s": self.timeline[-1]["t"] if self.timeline else 0.0,
                    "model": pipe.model.meta.get("version"), "steps": len(self.timeline), "n_events": len(self.events),
                    "latency": {k: {"mean_ms": float(np.mean(v))} for k, v in pipe.latency.items() if v},
                    "encrypted_store": self.store.encrypted, "counts_as_real_driving": data_kind == "real_driving"}
            d = ts.save(trip_id, meta, self.timeline, traces, np.concatenate(rep_tracks) if rep_tracks else np.zeros((0, 8), np.float32))
            np.savez_compressed(d / "replay.npz", H=np.array(rep_H, np.float32), scene=np.array(rep_scene, np.float32),
                                scene_cols=np.array(list(cols)), times=np.array([r["t"] for r in self.timeline], np.float32))
            with self.lock:
                self.state.update(status="stopped", trip_id=trip_id)
        except Exception as e:  # noqa: BLE001
            with self.lock:
                self.state = {"status": "error", "error": repr(e), "trace": traceback.format_exc()[-2000:]}
            try:
                cap.stop()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ smooth display (does not touch the analysis)
    def display_frame(self) -> np.ndarray | None:
        """Newest SOURCE frame (native rate, e.g. 30 fps) with the boxes / level of the last 10 Hz step drawn on it.
        Display only: the warning path and the stored results are unchanged."""
        cap, ov = self._cap, self._overlay
        item = cap.latest() if cap is not None else None
        if item is None or ov is None:
            with self.lock:
                return None if self.frame is None else self.frame.copy()
        from src.preprocessing.frame_extractor import resize_width
        from src.visualization.overlay import draw_frame
        rows, level, risk, p, t, width = ov
        # boxes only: the level / score are shown in Vietnamese on the page (cv2 text cannot render Vietnamese)
        return draw_frame(resize_width(item[2], width), rows)

    def stream_url(self, port: int = 8503) -> str:
        """Start (once) a localhost-only MJPEG server for the live view and return its URL. Streamlit re-drawing one image per
        rerun is jerky; a multipart JPEG stream is decoded continuously by the browser."""
        if self._srv is None:
            import cv2
            from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
            ctl = self

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):          # quiet
                    pass

                def do_GET(self):
                    if not self.path.startswith("/stream"):
                        self.send_error(404)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    blank = np.zeros((360, 640, 3), np.uint8)
                    try:
                        while True:
                            fr = ctl.display_frame()
                            ok, jpg = cv2.imencode(".jpg", blank if fr is None else fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                            if ok:
                                head = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg)
                                self.wfile.write(head + jpg.tobytes() + b"\r\n")
                            time.sleep(1 / 30)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        return

            self._srv = ThreadingHTTPServer(("127.0.0.1", port), H)
            self._srv.daemon_threads = True
            threading.Thread(target=self._srv.serve_forever, daemon=True, name="v4-live-mjpeg").start()
        return f"http://127.0.0.1:{self._srv.server_address[1]}/stream"

    def _close(self, ev: V4Event) -> None:
        rec_ev = getattr(ev, "_rec", None)
        if hasattr(ev, "_rec"):
            delattr(ev, "_rec")
        ev._rec_id = rec_ev.event_id if rec_ev else None
        self.events.append(ev)
        d = {k: v for k, v in ev.__dict__.items() if not k.startswith("_")}
        self.store.save(V4Event(**d))

    def _attach_clips(self, rec) -> None:
        done = {e.event_id: e for e in rec.done}
        for ev in self.events:
            rid = getattr(ev, "_rec_id", None)
            le = done.get(rid)
            stored = self.store.get(ev.event_id)
            if le is None:
                self.store.attach_clip(stored, None, "clip not recorded")
            else:
                stored.clip_offsets = {"pre_start": 0.0, "onset": le.pre_s, "post_end": le.pre_s + le.post_s}
                self.store.attach_clip(stored, Path(le.clip) if le.clip else None, le.clip_status)
