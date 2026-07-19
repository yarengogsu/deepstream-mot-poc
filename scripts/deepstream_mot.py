#!/usr/bin/env python3
# =============================================================================
# deepstream_mot.py
# -----------------------------------------------------------------------------
# Self-contained DeepStream MOT (Multi-Object Tracking) application for the PoC.
#
# Pipeline:
#   file -> decode -> nvstreammux -> nvinfer(PeopleNet) -> nvtracker(NvDCF)
#        -> nvvideoconvert -> nvdsosd -> nvvideoconvert -> H264 enc -> mp4
#
# While the pipeline runs, a probe on the OSD sink pad:
#   * reads every object's track id / class / confidence / bbox,
#   * writes a per-object label (ID + confidence) + a frame-level FPS overlay,
#   * accumulates everything needed for tracks.json and statistics.json.
#
# Outputs:
#   outputs/annotated.mp4   - video with boxes, IDs, confidence, FPS overlay
#   outputs/tracks.json     - per-frame track records
#   outputs/statistics.json - aggregate MOT statistics
#
# We use the DeepStream *Python* bindings (pyds) rather than the stock
# `deepstream-app` binary specifically because we need programmatic access to
# the track metadata to compute the requested statistics.
# =============================================================================
import os
import sys
import json
import time
import math
from collections import defaultdict, deque

import gi
gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib  # noqa: E402

import pyds  # noqa: E402

# PeopleNet class ids (see configs/labels_peoplenet.txt). We only track Person.
PERSON_CLASS_ID = 0
CLASS_NAMES = {0: "Person", 1: "Bag", 2: "Face"}


# =============================================================================
# Configuration from environment (docker-compose sets these)
# =============================================================================
class Config:
    def __init__(self):
        self.input = os.environ.get("INPUT_VIDEO", "/workspace/videos/input.mp4")
        self.output_video = os.environ.get("OUTPUT_VIDEO", "/workspace/outputs/annotated.mp4")
        self.tracks_json = os.environ.get("TRACKS_JSON", "/workspace/outputs/tracks.json")
        self.stats_json = os.environ.get("STATS_JSON", "/workspace/outputs/statistics.json")
        self.pgie_config = os.environ.get("PGIE_CONFIG", "/workspace/configs/pgie_peoplenet_config.txt")
        self.tracker_config = os.environ.get("TRACKER_CONFIG", "/workspace/configs/tracker_nvdcf_accuracy.yml")
        self.muxer_width = int(os.environ.get("MUXER_WIDTH", "1920"))
        self.muxer_height = int(os.environ.get("MUXER_HEIGHT", "1080"))
        # NvDCF accuracy preset processes at 960x544 (matches PeopleNet input).
        self.tracker_width = 960
        self.tracker_height = 544
        self.tracker_lib = "/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so"


# =============================================================================
# Statistics collector
# =============================================================================
class TrackStats:
    """Accumulates raw per-frame track data and derives MOT statistics.

    Note on ID-switch counting: a *true* MOTA ID-switch count requires ground
    truth. This PoC has no GT, so `id_switches` here is an unsupervised
    ESTIMATE - see estimate_id_switches(). Every other metric is measured
    directly from the tracker output and is exact.
    """

    def __init__(self, fps_hint=30.0):
        self.fps_hint = fps_hint
        # track_id -> aggregate info
        self.tracks = {}
        # per-frame list of (track_id, bbox) for the ID-switch estimator
        self.frame_boxes = []          # index == frame order; value == [(id, (l,t,w,h))]
        # full per-frame records for tracks.json
        self.frame_records = []
        self.last_frame_num = -1

    def update(self, frame_num, timestamp_s, objects):
        """objects: list of dict(id, class_id, confidence, tracker_confidence, bbox)."""
        self.last_frame_num = frame_num
        boxes = []
        rec_objs = []
        for o in objects:
            tid = o["id"]
            bbox = o["bbox"]
            boxes.append((tid, bbox))
            rec_objs.append({
                "id": tid,
                "class": CLASS_NAMES.get(o["class_id"], str(o["class_id"])),
                "confidence": round(o["confidence"], 4),
                "tracker_confidence": round(o["tracker_confidence"], 4),
                "bbox": [round(v, 1) for v in bbox],  # [left, top, width, height]
            })
            t = self.tracks.get(tid)
            if t is None:
                self.tracks[tid] = {
                    "first_frame": frame_num,
                    "last_frame": frame_num,
                    "hits": 1,
                    "appearances": [frame_num],
                    "class_id": o["class_id"],
                }
            else:
                t["last_frame"] = frame_num
                t["hits"] += 1
                t["appearances"].append(frame_num)

        self.frame_boxes.append(boxes)
        self.frame_records.append({
            "frame": frame_num,
            "timestamp_s": round(timestamp_s, 3),
            "num_objects": len(rec_objs),
            "objects": rec_objs,
        })

    # --- derived metrics -----------------------------------------------------
    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return inter / union if union > 0 else 0.0

    def count_recovered(self):
        """A track is 'recovered' if its frame appearances have a gap (it
        disappeared then came back with the SAME id) - i.e. NvDCF's shadow
        tracking / re-association bridged an occlusion. Returns (num_tracks_with
        _recovery, total_recovery_events)."""
        tracks_with_recovery = 0
        total_events = 0
        for t in self.tracks.values():
            apps = t["appearances"]
            gaps = sum(1 for i in range(1, len(apps)) if apps[i] - apps[i - 1] > 1)
            if gaps > 0:
                tracks_with_recovery += 1
                total_events += gaps
        return tracks_with_recovery, total_events

    def count_lost(self):
        """A track is 'lost' if it terminated before the end of the video (its
        last frame is well before the final processed frame)."""
        # tolerance: allow a few frames of slack at the very end
        tol = 5
        return sum(1 for t in self.tracks.values()
                   if t["last_frame"] < self.last_frame_num - tol)

    def estimate_id_switches(self, iou_thresh=0.5):
        """Unsupervised ID-switch estimate. Between consecutive frames, if an id
        disappears and a *new* id appears in nearly the same location
        (IoU > thresh with the vanished box), that is very likely the tracker
        having swapped the identity of the same physical person."""
        switches = 0
        first_seen = {tid: t["first_frame"] for tid, t in self.tracks.items()}
        for i in range(1, len(self.frame_boxes)):
            prev = {tid: bb for tid, bb in self.frame_boxes[i - 1]}
            cur = {tid: bb for tid, bb in self.frame_boxes[i]}
            vanished = {tid: bb for tid, bb in prev.items() if tid not in cur}
            # frame order index i corresponds to processed order; map to frame_num
            cur_frame_num = self.frame_records[i]["frame"]
            newly = {tid: bb for tid, bb in cur.items()
                     if first_seen.get(tid) == cur_frame_num}
            for _ntid, nbb in newly.items():
                if any(self._iou(nbb, vbb) > iou_thresh for vbb in vanished.values()):
                    switches += 1
        return switches

    def summary(self, measured_fps, processed_frames, wall_time_s):
        fps = self.fps_hint if self.fps_hint > 0 else 30.0
        durations_frames = [t["last_frame"] - t["first_frame"] + 1 for t in self.tracks.values()]
        avg_dur_frames = (sum(durations_frames) / len(durations_frames)) if durations_frames else 0.0
        recovered_tracks, recovery_events = self.count_recovered()
        return {
            "total_tracks": len(self.tracks),
            "id_switches_estimated": self.estimate_id_switches(),
            "lost_tracks": self.count_lost(),
            "recovered_tracks": recovered_tracks,
            "recovery_events": recovery_events,
            "average_track_duration_frames": round(avg_dur_frames, 2),
            "average_track_duration_seconds": round(avg_dur_frames / fps, 3),
            "processed_frames": processed_frames,
            "processing_fps": round(measured_fps, 2),
            "wall_time_seconds": round(wall_time_s, 2),
            "notes": (
                "id_switches_estimated is an UNSUPERVISED proxy (no ground "
                "truth available): a vanished id replaced by a brand-new id at "
                "the same location (IoU>0.5). recovered_tracks counts ids that "
                "survived an occlusion gap and returned with the same id."
            ),
        }


# =============================================================================
# FPS meter (instantaneous, smoothed) for the on-screen overlay
# =============================================================================
class FpsMeter:
    def __init__(self, window=30):
        self.times = deque(maxlen=window)
        self.start = None
        self.count = 0

    def tick(self):
        now = time.time()
        if self.start is None:
            self.start = now
        self.times.append(now)
        self.count += 1

    def instant(self):
        if len(self.times) < 2:
            return 0.0
        dt = self.times[-1] - self.times[0]
        return (len(self.times) - 1) / dt if dt > 0 else 0.0

    def overall(self):
        if self.start is None or self.count == 0:
            return 0.0, 0.0
        elapsed = time.time() - self.start
        return (self.count / elapsed if elapsed > 0 else 0.0), elapsed


# =============================================================================
# Application
# =============================================================================
class App:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.stats = TrackStats()
        self.fps = FpsMeter()
        self.loop = None
        self.pipeline = None
        self.finalized = False

    # ---- source bin (uridecodebin) -------------------------------------
    def _on_pad_added(self, decodebin, pad, mux_sink_pad):
        caps = pad.get_current_caps() or pad.query_caps(None)
        name = caps.to_string()
        if name.startswith("video/"):
            if pad.link(mux_sink_pad) != Gst.PadLinkReturn.OK:
                sys.stderr.write("ERROR: failed to link decoder to streammux\n")

    def build(self):
        Gst.init(None)
        self.pipeline = Gst.Pipeline.new("mot-pipeline")

        def make(factory, name):
            e = Gst.ElementFactory.make(factory, name)
            if not e:
                raise RuntimeError(f"Could not create GStreamer element: {factory}")
            self.pipeline.add(e)
            return e

        # --- Source: uridecodebin handles demux + HW decode of the mp4 -------
        src = make("uridecodebin", "source")
        abspath = os.path.abspath(self.cfg.input)
        src.set_property("uri", f"file://{abspath}")

        # --- Batch muxer ----------------------------------------------------
        mux = make("nvstreammux", "muxer")
        mux.set_property("batch-size", 1)
        mux.set_property("width", self.cfg.muxer_width)
        mux.set_property("height", self.cfg.muxer_height)
        mux.set_property("live-source", 0)
        # 4 ms push timeout is fine for file playback.
        mux.set_property("batched-push-timeout", 4000000)

        # --- Detector (PeopleNet via nvinfer) -------------------------------
        pgie = make("nvinfer", "primary-detector")
        pgie.set_property("config-file-path", self.cfg.pgie_config)

        # --- Tracker (NvDCF) ------------------------------------------------
        tracker = make("nvtracker", "tracker")
        tracker.set_property("ll-lib-file", self.cfg.tracker_lib)
        tracker.set_property("ll-config-file", self.cfg.tracker_config)
        tracker.set_property("tracker-width", self.cfg.tracker_width)
        tracker.set_property("tracker-height", self.cfg.tracker_height)
        tracker.set_property("display-tracking-id", 1)
        # Keep past-frame data so shadow-tracked (occluded) objects are reported.
        try:
            tracker.set_property("tracking-id-reset-mode", 0)
        except Exception:
            pass

        # --- OSD path -------------------------------------------------------
        conv1 = make("nvvideoconvert", "conv-osd")
        osd = make("nvdsosd", "osd")
        osd.set_property("process-mode", 1)     # GPU rendering
        osd.set_property("display-text", 1)

        # --- Encode to mp4 --------------------------------------------------
        conv2 = make("nvvideoconvert", "conv-enc")
        capsfilter = make("capsfilter", "enc-caps")
        capsfilter.set_property(
            "caps", Gst.Caps.from_string("video/x-raw(memory:NVMM), format=NV12"))
        encoder = make("nvv4l2h264enc", "encoder")
        # 4 Mbps is plenty for an evaluation clip; H264 for broad compatibility.
        encoder.set_property("bitrate", 4000000)
        try:
            encoder.set_property("preset-level", 1)
            encoder.set_property("insert-sps-pps", 1)
        except Exception:
            pass
        parser = make("h264parse", "parser")
        container = make("qtmux", "mux-mp4")
        sink = make("filesink", "sink")
        os.makedirs(os.path.dirname(self.cfg.output_video), exist_ok=True)
        sink.set_property("location", self.cfg.output_video)
        sink.set_property("sync", 0)
        sink.set_property("async", 0)

        # --- Link the fixed-pad chain ---------------------------------------
        mux.link(pgie)
        pgie.link(tracker)
        tracker.link(conv1)
        conv1.link(osd)
        osd.link(conv2)
        conv2.link(capsfilter)
        capsfilter.link(encoder)
        encoder.link(parser)
        parser.link(container)
        container.link(sink)

        # --- Link dynamic decoder pad to the muxer --------------------------
        # request_pad_simple() exists on GStreamer >= 1.20 (DeepStream 8.x);
        # fall back to the older get_request_pad() name just in case.
        if hasattr(mux, "request_pad_simple"):
            mux_sink_pad = mux.request_pad_simple("sink_0")
        else:
            mux_sink_pad = mux.get_request_pad("sink_0")
        src.connect("pad-added", self._on_pad_added, mux_sink_pad)

        # --- Attach the metadata probe on the OSD sink pad ------------------
        osd_sink = osd.get_static_pad("sink")
        osd_sink.add_probe(Gst.PadProbeType.BUFFER, self._osd_probe, None)

    # ---- metadata probe -------------------------------------------------
    def _osd_probe(self, pad, info, _u):
        buf = info.get_buffer()
        if not buf:
            return Gst.PadProbeReturn.OK
        batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
        if not batch_meta:
            return Gst.PadProbeReturn.OK

        self.fps.tick()
        inst_fps = self.fps.instant()

        l_frame = batch_meta.frame_meta_list
        while l_frame is not None:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
            frame_num = frame_meta.frame_num
            # buf_pts is in nanoseconds.
            ts = frame_meta.buf_pts / 1e9 if frame_meta.buf_pts else frame_num / 30.0

            objects = []
            active = 0
            l_obj = frame_meta.obj_meta_list
            while l_obj is not None:
                obj = pyds.NvDsObjectMeta.cast(l_obj.data)
                if obj.class_id == PERSON_CLASS_ID:
                    active += 1
                    r = obj.rect_params
                    bbox = (float(r.left), float(r.top), float(r.width), float(r.height))
                    conf = max(0.0, float(obj.confidence))
                    tconf = float(obj.tracker_confidence)
                    objects.append({
                        "id": int(obj.object_id),
                        "class_id": int(obj.class_id),
                        "confidence": conf,
                        "tracker_confidence": tconf,
                        "bbox": bbox,
                    })
                    self._label_object(obj, conf)
                l_obj = l_obj.next

            self.stats.update(frame_num, ts, objects)
            self._draw_frame_overlay(batch_meta, frame_meta, inst_fps, frame_num, active)
            l_frame = l_frame.next

        return Gst.PadProbeReturn.OK

    def _label_object(self, obj, conf):
        """Write 'ID:<n>  <conf>' above each box and colour the box."""
        try:
            # Box styling
            rp = obj.rect_params
            rp.border_width = 3
            rp.border_color.set(0.0, 0.8, 1.0, 1.0)  # cyan
            # Text
            tp = obj.text_params
            tp.display_text = f"ID:{obj.object_id}  {conf:.2f}"
            tp.x_offset = max(0, int(obj.rect_params.left))
            tp.y_offset = max(0, int(obj.rect_params.top) - 18)
            tp.font_params.font_name = "Serif"
            tp.font_params.font_size = 12
            tp.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
            tp.set_bg_clr = 1
            tp.text_bg_clr.set(0.0, 0.0, 0.0, 0.55)
        except Exception:
            pass

    def _draw_frame_overlay(self, batch_meta, frame_meta, fps, frame_num, active):
        try:
            dmeta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
            dmeta.num_labels = 1
            txt = dmeta.text_params[0]
            txt.display_text = (
                f"DeepStream MOT (PeopleNet + NvDCF)  |  "
                f"FPS: {fps:0.1f}  |  Frame: {frame_num}  |  Active tracks: {active}"
            )
            txt.x_offset = 15
            txt.y_offset = 20
            txt.font_params.font_name = "Serif"
            txt.font_params.font_size = 14
            txt.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
            txt.set_bg_clr = 1
            txt.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)
            pyds.nvds_add_display_meta_to_frame(frame_meta, dmeta)
        except Exception:
            pass

    # ---- bus / lifecycle -------------------------------------------------
    def _on_bus(self, bus, msg):
        t = msg.type
        if t == Gst.MessageType.EOS:
            sys.stdout.write("\n==> End of stream\n")
            self._finalize()
            self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            sys.stderr.write(f"\nERROR: {err}: {dbg}\n")
            self._finalize()
            self.loop.quit()
        elif t == Gst.MessageType.WARNING:
            err, dbg = msg.parse_warning()
            sys.stderr.write(f"WARNING: {err}: {dbg}\n")
        return True

    def _finalize(self):
        if self.finalized:
            return
        self.finalized = True
        overall_fps, wall = self.fps.overall()

        # tracks.json
        os.makedirs(os.path.dirname(self.cfg.tracks_json), exist_ok=True)
        with open(self.cfg.tracks_json, "w") as f:
            json.dump({
                "pipeline": "PeopleNet + NvDCF (DeepStream)",
                "frames": self.stats.frame_records,
            }, f, indent=2)

        # statistics.json
        summary = self.stats.summary(overall_fps, self.fps.count, wall)
        with open(self.cfg.stats_json, "w") as f:
            json.dump(summary, f, indent=2)

        sys.stdout.write("\n===== STATISTICS =====\n")
        for k, v in summary.items():
            if k == "notes":
                continue
            sys.stdout.write(f"  {k:32s}: {v}\n")
        sys.stdout.write(f"\n  tracks.json      -> {self.cfg.tracks_json}\n")
        sys.stdout.write(f"  statistics.json  -> {self.cfg.stats_json}\n")
        sys.stdout.write(f"  annotated.mp4    -> {self.cfg.output_video}\n")

    def run(self):
        if not os.path.isfile(self.cfg.input):
            sys.stderr.write(
                f"ERROR: input video not found: {self.cfg.input}\n"
                "Place your clip at videos/input.mp4 (see README).\n")
            return 2

        self.build()
        self.loop = GLib.MainLoop()
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self._on_bus)

        sys.stdout.write("==> Starting pipeline (first run builds the TensorRT engine; be patient)\n")
        self.pipeline.set_state(Gst.State.PLAYING)
        try:
            self.loop.run()
        except KeyboardInterrupt:
            self._finalize()
        finally:
            self.pipeline.set_state(Gst.State.NULL)
        return 0


def main():
    cfg = Config()
    sys.exit(App(cfg).run())


if __name__ == "__main__":
    main()
