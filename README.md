# deepstream-mot-poc

An **isolated Proof of Concept** that runs NVIDIA's official detection +
tracking stack (**PeopleNet** detector + **NvDCF** tracker on **DeepStream 8.x /
TensorRT**) so we can compare its **ID stability through heavy occlusions**
against our current **YOLO11s + ByteTrack** pipeline.

> This is **not** the production repository. No SAFİR code is used or
> reproduced here. This repo exists purely to evaluate whether NVIDIA's
> official stack tracks people through occlusions more reliably.

---

## What it does

```
videos/input.mp4
        │
        ▼
  ┌──────────────────────────────────────────────────────────────┐
  │  DeepStream pipeline (all NVIDIA official components)         │
  │                                                              │
  │  decode → nvstreammux → nvinfer(PeopleNet) → nvtracker(NvDCF) │
  │         → nvdsosd → H.264 encode → mp4                        │
  └──────────────────────────────────────────────────────────────┘
        │
        ▼
  outputs/annotated.mp4      boxes + track IDs + confidence + FPS overlay
  outputs/tracks.json        per-frame track records
  outputs/statistics.json    total/lost/recovered tracks, ID-switch estimate, FPS
```

Everything runs **inside Docker**. The only NVIDIA components used are the
official detector (PeopleNet) and the official tracker (NvDCF) — no YOLO,
ByteTrack, BoT-SORT, DeepSORT or OC-SORT anywhere.

---

## Repository layout

```
deepstream-mot-poc/
├── docker/
│   └── Dockerfile                     # DeepStream 8.x + pyds
├── configs/
│   ├── pgie_peoplenet_config.txt      # PeopleNet detector (nvinfer) config
│   ├── tracker_nvdcf_accuracy.yml     # NvDCF tracker - accuracy preset
│   └── labels_peoplenet.txt           # Person / Bag / Face
├── scripts/
│   ├── deepstream_mot.py              # the DeepStream MOT application (pyds)
│   ├── download_models.sh            # fetches PeopleNet (and optional ReID)
│   ├── entrypoint.sh                 # container entrypoint
│   └── run.sh                        # host convenience wrapper
├── videos/                            # put input.mp4 here (git-ignored)
├── outputs/                           # annotated.mp4 + json land here
├── models/                            # downloaded models (git-ignored)
├── docker-compose.yml
└── README.md
```

---

## Requirements

- NVIDIA GPU (dGPU, Turing or newer recommended)
- Recent NVIDIA driver
- Docker + [`nvidia-container-toolkit`](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Outbound network access on the **first** run (to pull the DeepStream base
  image and the PeopleNet model; both are cached afterwards)

---

## How to run

1. **Add your clip** — copy the exact same video you feed YOLO11s + ByteTrack:

   ```bash
   cp /path/to/your/clip.mp4 videos/input.mp4
   ```

2. **Run it:**

   ```bash
   docker compose up          # build + run
   ```

   or

   ```bash
   ./scripts/run.sh
   ```

On the **first** run the container downloads PeopleNet and TensorRT builds the
detector engine (this takes a few minutes — subsequent runs reuse the cached
`.engine`).

3. **Collect the results** from `outputs/`:
   - `annotated.mp4` — bounding boxes, track IDs, per-box confidence, FPS overlay
   - `tracks.json` — every object in every frame (id / class / confidence / bbox)
   - `statistics.json` — the aggregate metrics below

> If `videos/input.mp4` is missing the container exits with a clear message —
> no silent no-op.

---

## Statistics produced (`statistics.json`)

| Field | Meaning |
|---|---|
| `total_tracks` | number of unique track IDs created over the clip |
| `id_switches_estimated` | **estimate** (no ground truth): a vanished ID replaced by a brand-new ID in the same location (IoU>0.5) — a likely identity swap |
| `lost_tracks` | tracks that terminated before the end of the video |
| `recovered_tracks` | tracks that survived an occlusion **gap** and returned with the **same** ID (NvDCF shadow-tracking / re-association working) |
| `recovery_events` | total number of such gap-bridging recoveries |
| `average_track_duration_frames` / `_seconds` | mean track lifetime |
| `processing_fps` | end-to-end throughput measured during the run |

**Honesty note:** a *true* MOTA ID-switch count needs annotated ground truth,
which this PoC does not have. `id_switches_estimated` is a transparent,
unsupervised proxy (documented in `statistics.json → notes`). `recovered_tracks`
is measured directly from the tracker output and is the most meaningful signal
for the occlusion question — it counts exactly the cases where an ID was kept
across an occlusion.

---

## Design decisions & documentation

### Why PeopleNet was selected

- **Purpose-built for people.** PeopleNet (DetectNet_v2 / ResNet-34) is trained
  by NVIDIA specifically to detect *persons* (plus bag/face) on large,
  surveillance-style datasets. This PoC is about tracking **people** through
  occlusions, so a dedicated person detector gives cleaner, more temporally
  consistent boxes than a generic COCO detector — and box consistency directly
  drives tracker stability.
- **Officially supported & TensorRT-native.** It is a first-party NGC model that
  drops straight into `nvinfer`, so there is no custom parser, no third-party
  weights, and the whole pipeline stays "NVIDIA official" end-to-end.
- **Right altitude for the comparison.** YOLO11s is a general detector; PeopleNet
  is the closest official NVIDIA analogue for the *person* class, which keeps the
  comparison focused on the **tracker** rather than on detector class coverage.

We run PeopleNet in **FP16** (not INT8) on purpose: this PoC values detection
robustness over FPS, and FP16 keeps essentially full recall on the small,
partially-occluded people that are hardest to track. (An INT8 calibration table
is also downloaded, so switching is a one-line change in the pgie config.)

### Why NvDCF was selected

- **It is appearance-aware.** NvDCF learns a **Discriminative Correlation Filter**
  visual model (HOG + Color Names features) for every target. When two people
  cross or one is briefly hidden, NvDCF can re-lock onto the correct person by
  **appearance**, not just by box position.
- **Built-in occlusion survival ("shadow tracking").** When a target has no
  matching detection (fully occluded), NvDCF keeps predicting it with its
  Kalman + appearance model for up to `maxShadowTrackingAge` frames and then
  re-attaches the **same ID** when the person reappears. We set this to 90 frames
  (~3 s at 30 fps) — the single biggest lever for ID stability.
- **Official, GPU-accelerated, no external tracker.** It ships with DeepStream
  (`libnvds_nvmultiobjecttracker.so`), needs no third-party code, and runs on the
  GPU alongside the detector.
- **Optional deep ReID.** For the strongest possible re-association after long
  occlusions, a deep ReID embedding block is included (commented out) in the
  tracker config — enable it with `download_models.sh --with-reid`.

### How this differs from ByteTrack

| | **NvDCF** (this PoC) | **ByteTrack** (current) |
|---|---|---|
| Core idea | Correlation-filter **visual** tracker + Kalman + data association | **Motion-only** association (Kalman + IoU), matches high *and* low score boxes |
| Appearance model | Yes — HOG + Color Names per target (optional deep ReID) | No appearance model at all |
| Occlusion handling | Shadow-tracks occluded targets and re-locks by appearance | Relies on IoU/motion continuity; struggles when boxes stop overlapping |
| Re-identification | Yes (shadow tracking; deep ReID optional) | None built in |
| Cost | Heavier (per-target visual model on GPU) | Very light / very fast |
| Detector coupling | Runs on any DeepStream detector | Detector-agnostic, but leans on high recall incl. low-conf boxes |

In short: **ByteTrack is a fast motion tracker; NvDCF is an appearance tracker.**
The whole reason to run this PoC is that appearance information is exactly what a
motion-only tracker lacks during heavy occlusions.

### Expected advantages of NvDCF over ByteTrack

- **Better ID retention through full occlusions**, because it keeps a visual
  model and shadow-tracks the occluded target instead of dropping it.
- **Fewer ID switches when people cross**, because association uses appearance,
  not just box overlap.
- **Same-ID recovery** after a person is briefly hidden (measured as
  `recovered_tracks`).

### Expected disadvantages of NvDCF vs ByteTrack

- **Lower FPS.** Learning/updating a per-target correlation filter (HOG + Color
  Names, high-res features, optional ReID) is heavier than ByteTrack's IoU math.
  We accept this — the PoC explicitly prefers robustness over speed.
- **Can drift / lock onto background** if the appearance model adapts to a bad
  patch during a long occlusion.
- **Can be over-sticky.** Aggressive shadow tracking (90 frames) may keep an ID
  alive on a target that has actually left, inflating track duration.
- **Tuning surface is larger.** Many knobs (in `tracker_nvdcf_accuracy.yml`) vs
  ByteTrack's handful of thresholds.

---

## Tuning notes

All config options are commented inline. The occlusion-critical knobs live in
`configs/tracker_nvdcf_accuracy.yml`:

- `maxShadowTrackingAge` — how long an occluded ID survives (raise for longer
  occlusions, lower if IDs get "stuck").
- `matchingScoreWeight4VisualSimilarity` — how much appearance drives
  association (raised here so appearance beats pure box overlap).
- `useHog` / `useColorNames` / `featureImgSizeLevel` — appearance-model strength
  (all set for accuracy, at an FPS cost).

The detector confidence lives in `configs/pgie_peoplenet_config.txt`
(`pre-cluster-threshold` for class 0 / Person).

---

## Fair-comparison checklist

To make the eventual comparison against YOLO11s + ByteTrack meaningful:

1. Use the **exact same** `videos/input.mp4` for both pipelines.
2. Compare on the same metrics: `total_tracks`, `recovered_tracks`,
   `id_switches_estimated`, `average_track_duration`, and `processing_fps`.
3. Watch `annotated.mp4` around the occlusion moments — the qualitative "did the
   ID survive?" check is as important as the numbers.
