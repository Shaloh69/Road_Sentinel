# Training the vehicle detection model

How the Busay vehicle model is built, why it currently produces phantom
detections, and the method for fixing them. Written 2026-09-05.

## The problem this is solving

The deployed model (`vehicle_yolo26n_20260203_032528/weights/best.pt`, 5.4 MB)
reports **mAP50 0.90 / mAP50-95 0.70**, yet in the field it:

* boxes a **guardrail post** as `truck 0.51` — above the production threshold —
  and attaches a fabricated `39 km/h` to it
* logs a motionless object at ~(555, 345) roughly **eight times a second**,
  inflating "vehicles today"

Those two numbers cannot both be right. The mAP is measured on a validation set
that does not resemble the road.

### Evidence: the video test

`testing/annotate_video.py` replays a real night clip through the exact Pi
pipeline (rotate, downscale to 640, JPEG q50, POST to the live service).
1,069 frames:

```
frames with a box: 575 (54%)
total detections : 635
by class         : truck=326, motorcycle=275, car=31, bus=3
confidence       : min=0.25 median=0.36 max=0.78
above prod 0.50  : 87/635 (14%)
```

`truck` dominates at 326 while making up only **10%** of the training boxes,
and `car` collapses to 31 despite being **23%**. The model is not slightly off
on this footage; its class posterior is close to unusable in the dark.

**This rules out lowering the threshold to 0.35.** At 0.50 it already boxes
scenery. Lowering it multiplies phantoms.

### Evidence: the phantom, isolated and identified ✅

`training/mine_hard_negatives.py scan` was run against the night clip on
irm-pc's GPU using the deployed weights. Of **87 tracks**, exactly **2** were
static enough to be flagged:

```
#0  truck       conf=0.63  6.4s  drift=6.4px  box=[0.2, 254.6, 102.6, 360.0]
#1  motorcycle  conf=0.55  2.1s  drift=5.4px  box=[44.1, 263.6,  97.1, 359.2]
```

The review crops were inspected by eye. **Both boxes land on the same fixed
object** — the concrete road-edge barrier at the bottom-left shoulder, where the
carriageway bends into the curve. It is not a vehicle in any frame.

That single piece of roadside furniture is being reported as a **truck at 0.63**
and a **motorcycle at 0.55**. Two different classes, on one static object, both
comfortably above the production threshold of 0.50.

This confirms the diagnosis and settles the remedy:

* It is **not a threshold problem.** 0.63 clears any threshold that still lets
  real vehicles through. Raising the threshold cannot separate these.
* It is **not fixable with more public data.** The barrier is unique to this
  road. Only frames of *this* shoulder can teach the model what it is.
* It **is** a background-image problem, exactly the case the literature
  describes.

### Evidence: what is wrong with the dataset

Measured on `datasets/processed/busay_vehicle_detection`:

| Finding | Value | Why it matters |
|---|---|---|
| Train images | 11,493 | — |
| **Val images** | **247 (2.1%)** | Far below the standard 10%. Too small to resolve a real difference between runs. |
| **`bicycle` instances** | **0** | A declared class the model has never seen. It can only ever be a source of spurious output. |
| Class skew | motorcycle 65,223 · car 23,869 · truck 10,757 · bus 5,403 | 6:1 imbalance head to tail. |
| `path:` in data.yaml | `C:\Projects\...\scripts\training\..\..` | Absolute path into a **different checkout on another drive**, which exists on this machine. Training could silently read the wrong data. |

The val split is also drawn from the same Roboflow sources as train, so 0.90
mAP measures *interpolation within those datasets* — not performance on a
Cebu blind curve at night. This is the textbook case of a metric that looks
finished and predicts nothing.

## What the literature says

Sources consulted:

* [Tips for Best YOLO Training Results — Ultralytics](https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results)
* [Downloading Background Images For YOLO Training](https://y-t-g.github.io/tutorials/bg-images-for-yolo/)
* [What does "background" in the confusion matrix mean? — ultralytics/yolov5 #9907](https://github.com/ultralytics/yolov5/discussions/9907)
* [High False Positives After Scaling YOLO Model and Dataset — ultralytics #23043](https://github.com/orgs/ultralytics/discussions/23043)
* [Training Strategy, Data Splits, and Hard Negatives for YOLOv11-Nano — ultralytics #22888](https://github.com/ultralytics/ultralytics/issues/22888)
* [Is hard negative mining used in YOLOv8? — ultralytics #3466](https://github.com/ultralytics/ultralytics/issues/3466)
* [Model Testing guide — Ultralytics](https://docs.ultralytics.com/guides/model-testing)
* [Train/Validation/Test split — Roboflow](https://blog.roboflow.com/train-test-split/)
* [Train Test Validation Split: Best Practices — Lightly](https://www.lightly.ai/blog/train-test-validation-split)
* [On the Value of Out-of-Distribution Testing (Goodhart's Law)](https://arxiv.org/pdf/2005.09241)

The four points that apply directly here:

**1. Background images are the fix for false positives.** An image with an
**empty label file** teaches the model what "nothing here" looks like.
Ultralytics' own guidance is 0–10% (COCO ships ~1%). More recent measurement
across YOLOv8-n and YOLOv11-m found FP count **minimised near 20%**, with
recall and mAP50 also peaking there — but **declining beyond it**, as too many
negatives push the model into over-conservatism and it starts missing real
objects. So 20% is a ceiling to approach, not exceed.

**2. Hard negative mining beats threshold tuning.** The recommended loop is:
run inference, collect the false positives, fold them back in as background,
retrain. Raising the confidence threshold at inference "helps short-term but
does not fix the root cause" — and here it is not even available, because the
phantoms already clear 0.50.

**3. The generic fix for domain shift is a small amount of your own
environment.** Public data cannot supply this. **No dataset on earth contains
our guardrail.** Frames from the Busay cameras are the only thing that can
teach the model that this particular post is not a truck.

**4. Val and test must be separated, and one val set should be
production-realistic.** All tuning happens on val; test is touched once. The
Ultralytics data YAML accepts a **list** of val sets, which lets a curated
regression set track regressions while a Busay-realistic set tracks domain
shift. The 0.90 figure is a live demonstration of Goodhart's law.

## The pipeline

### 1. Acquire and harmonise — `training/acquire_datasets.py`

Adds three sources to the existing Busay data:

| Key | Roboflow project | Images | Why |
|---|---|---|---|
| `ph` | [`vehicle-detection-and-data-generation/ph-vehicles-728sm`](https://universe.roboflow.com/vehicle-detection-and-data-generation/ph-vehicles-728sm) | ~4,936 | Philippine vehicles. Jeepneys, tricycles and habal-habal appear in no other public dataset and are most of Busay's traffic. |
| `thammasat` | [`thammasat-university-voac4/vehicle-detection-from-cctv-night`](https://universe.roboflow.com/thammasat-university-voac4/vehicle-detection-from-cctv-night) | ~524 | Night CCTV from a fixed pole — the exact geometry and lighting the model is currently worst at. |
| `uadetrac` | [`cs474-ug2-vehicle-detection/ua-detrac-rvwkg`](https://universe.roboflow.com/cs474-ug2-vehicle-detection/ua-detrac-rvwkg) | large | Fixed-camera surveillance benchmark; scale and viewpoint variety. |

**Requires a Roboflow API key** (free, <https://app.roboflow.com/settings/api>).
There is no anonymous programmatic download path.

#### The taxonomy trap

The sources do not share a taxonomy. Thammasat has a generic `vehicle`
alongside `car`; UA-DETRAC has `van` and `others`. There is no honest mapping
from a generic `vehicle` box to one of five specific classes.

The tempting shortcut — drop the box, keep the image — is **actively harmful**.
An unlabelled real vehicle in a training image teaches the model that a vehicle
is background. That manufactures **false negatives** on the one road that
matters, which is the failure direction that gets someone hurt.

**Policy: if an image contains any box that cannot be mapped, the whole image
is excluded.** Every exclusion is counted and printed. `--map-generic-to car`
overrides this, and is opt-in on purpose.

### 2. Mine hard negatives — `training/mine_hard_negatives.py`

This is the step that actually addresses the guardrail.

`scan` tracks detections by IoU across frames and proposes any cluster whose
centroid drifts **< 12 px over ≥ 2 s** — on a pole-mounted camera, a box that
does not move is scenery.

**It deliberately does not auto-accept.** A genuinely stopped vehicle is also
motionless, and `stopped_vehicle` is an incident this system must detect.
Auto-labelling static detections as background would train the model to ignore
exactly the hazard it exists to warn about. So `scan` writes annotated crops to
`mined/review/`, a human deletes any crop showing a real vehicle, and `accept`
converts only the survivors into background images with empty labels.

```bash
python mine_hard_negatives.py scan clip.mp4 --out mined/ --weights best.pt
#   ... review mined/review/ by eye, delete real vehicles ...
python mine_hard_negatives.py accept mined/ --dataset <dataset_root>
```

Target: negatives at **10–20%** of the training set, per the finding above.

### 2b. Mine labelled night frames from the recordings — `training/mine_night_frames.py`

Added 2026-11-29. The cameras' own 5-minute recordings
(`E:\RoadSentinel\media\recordings`) are real night footage of this road, so
they supply both kinds of example the model lacks: phantoms (as background) and
real night vehicles (as labels).

1. `scan` replays each recording through the DEPLOYED tracker and keeps
   positives (a tracker-confirmed moving vehicle, nothing ambiguous in the
   frame) and negatives (nothing moving or ambiguous). It skips frames carrying
   the recorder's burned-in boxes: training on those would teach "yellow
   rectangle = vehicle". On B's early clips that was up to 85% of frames.
2. `assist` re-detects each candidate at confidence 0.10 and lists boxes the
   tracker did not report, because the model scores far or dark vehicles there.
3. A human reviews contact sheets. Static tracks: parked vehicle or phantom.
   Extra boxes: vehicle or not. Every frame: is any visible vehicle still
   unlabelled? If so the frame is dropped. Wrong tracker labels (people, the
   house, a helmet, the clock overlay) are marked not-vehicle so they teach
   background.
4. `build` writes YOLO labels, splitting by recording.

First run (night of 2026-11-28, 21 recordings; the 4 replay-test recordings
held out): 282 candidates, 171 kept after review, 156 boxes (truck 96 —
mostly the same two parked pickups — car 31, motorcycle 29), 37 pure
background frames. Classes follow `acquire_datasets.py` NAME_MAP (tricycle
and scooter -> motorcycle, pickup and van -> truck).

What the review found, recorded because it bounds what this data can do:

* **Many "empty" frames contained moving vehicles the model never detected,
  even at 0.10** — headlights, motion-blurred motorcycles. Those are the
  model's real misses at night. They were DROPPED, not labelled: a box drawn
  by eye from a contact sheet is not accurate enough. Labelling them in a real
  tool (CVAT / Label Studio / Roboflow) is the highest-value next step.
* Camera B's far end almost always shows parked cars; a frame was usable only
  when they were labelled.

**Fine-tune on it (2026-11-29) — `training/finetune_night.py`.** Starting from the deployed
`vehicle_yolo26n_20260203_032528/best.pt`, not from scratch: train = base
train + night train oversampled ×4; val = base valid + night valid. 30 epochs,
SGD lr0 0.002, lrf 0.1, warmup 1, close_mosaic 5, imgsz 640, batch 16, seed 0;
1.2 h on the 3060 Ti; best epoch 28. Output:
`models/runs/vehicle/vehicle_yolo26n_night_20261129/weights/best.pt`.

The combined val mAP50 barely moved (0.904 at epoch 1 → 0.912), because about
1,000 of its boxes are daytime. Scored per set, old weights vs new:

| Set | Old P / R | New P / R | Old mAP50 / 50-95 | New mAP50 / 50-95 |
|---|---|---|---|---|
| base valid | 0.772 / 0.916 | 0.832 / 0.862 | 0.900 / 0.695 | 0.908 / 0.694 |
| base test | 0.759 / 0.797 | 0.832 / 0.786 | 0.823 / 0.643 | 0.838 / 0.644 |
| night valid (14 img) | 0.076 / 0.667 | 0.959 / 0.944 | 0.225 / 0.212 | 0.948 / 0.856 |

So the daytime sets show no forgetting. The night score is large but comes from
14 images of the same scene, taken on the same nights as the training frames
(other recordings), so treat it as an upper bound.

The more honest test is a replay of the 4 held-out recordings through the full
tracker (confirmation rule, Node count), reviewed by eye:

| Recording | Old count | New count |
|---|---|---|
| 56706ae9 (B) | 3 | 1 |
| d4d05a01 (B) | 10 | 21 |
| 8d2dc71c (A) | 5 | 14 |
| c4f266f6 (A) | 8 | 14 |
| barrier clip ea968557 | 0 | 0 |

By eye: old model, 24 of 26 counted were real; new model, about 44–46 of 50.
The new errors are mostly **pedestrians** counted as vehicles (2), one dark
object on the road, and two cars that split into two tracks. Many real
motorcycles are still missed (seen for only 1–3 frames, or never detected). Next
data round: label pedestrians as background, and label the missed headlights in
a real labelling tool.

### 2c. Daytime frames, labelled by a teacher model — `training/teacher_label.py`

Added 2026-11-30, from that day's recordings (11:42–12:56, both cameras).

**Why a teacher.** In plain daylight the deployed nano model missed vehicles
close to the camera and fully visible — seen from the pole they are top-down
(a delivery motorcycle in the middle of Camera A's road, a scooter and rider in
full view). `mine_night_frames.py` labels only what that same model already
detects, so exactly those vehicles would have stayed unlabelled. A large
COCO-pretrained model (`yolo11x`) finds them. Its two-wheeler boxes are grown
over the rider (our convention); COCO classes map to ours, and tricycles,
pickups and vans are corrected in review per `acquire_datasets.py`.

**The teacher misses small, far vehicles**, which the tracker catches, so the
labels are the union: teacher boxes, plus the tracker's confirmed-moving and
reviewed-parked boxes wherever no teacher box covers them. Review found two
tracker errors, now rules: a tracker box mostly inside a teacher box (a bike's
wheel boxed again) is dropped, and one the teacher sees as a person and not
as any vehicle (even at 0.05) is dropped.

Steps: `mine_night_frames.py scan` (frames with the recorder's burned-in boxes
skipped), review the static tracks, `teacher_label.py label`, by-eye review of
focused sheets (every frame where the teacher said bicycle or bus, every frame
left with no box, a 36-frame sample), `teacher_label.py build`.

What the review found:

* **Daytime phantoms are different from night ones**: the tyres on Camera A's
  road ("car", up to 89 s), a decorative wall grille ("motorcycle", up to
  292 s), the camera's timestamp overlay ("truck"), the railing's shadow on
  Camera B's road ("truck", up to 164 s), the yellow house's front ("truck").
  All are in the data as background.
* 26 of 123 "empty" frames still held a vehicle (mostly tricycles and far
  motorcycles) and were dropped; the rest are true negatives.
* The teacher calls tricycles bus/truck/car and pickups or vans bus/car; those
  were overridden.

Result (`busay_day`): 21 recordings scanned (one excluded, finished after the
review), train 271 labelled + 117 background, valid 36 + 13 (one clip per
camera held out: `bc66d0e6` A, `f3ec7ebb` B), 438 boxes, 45 frames dropped.
Decisions are kept in `datasets/day_teacher/decisions.json` on irm-pc.

Fine-tune: `training/finetune_day.py`, from the night model, on base + night ×4
+ day ×3, validated on all three. Early-stopped at epoch 20 (best 10), 1.0 h.
Output: `models/runs/vehicle/vehicle_yolo26n_day_20261130/weights/best.pt`.

Per set, deployed (Feb) vs night (11-29) vs day (11-30) weights:

| Set | mAP50 dep / night / day | Recall dep / night / day |
|---|---|---|
| base valid | 0.900 / 0.908 / 0.896 | 0.916 / 0.862 / 0.825 |
| base test | 0.823 / 0.838 / 0.837 | 0.797 / 0.786 / 0.780 |
| night valid (14 img) | 0.225 / 0.948 / 0.948 | 0.667 / 0.944 / 0.939 |
| day valid (49 img) | 0.212 / 0.244 / **0.383** | 0.164 / 0.257 / **0.572** |

Day valid is still low in absolute terms: its labels include small far
vehicles that all three models struggle with, and it is only 49 images.

Full-tracker replay of the two held-out day recordings, checked by eye:

| Recording | Deployed: counted (real) | Day: counted (real) |
|---|---|---|
| bc66d0e6 (A) | 19 (16) | 28 (~25) |
| f3ec7ebb (B) | 12 (~8-10 distinct, fragments) | 9 (9, ≤1 duplicate) |

Both models' false counts on A are the same kind: pedestrians under
umbrellas (3 each). On B the deployed model also tracked the fence shadow and
the yellow house (8 phantom tracks, never counted because static); the day
model had none. The day model missed a white car on A and a white truck and a
child's bicycle on B that the deployed model counted (seen 2-6 frames).
Next data round: umbrellas and pedestrians as background, more cars.

### 3. Train

On irm-pc (RTX 3060 Ti, 8 GB). Verified present: torch 2.5.1+cu121, CUDA
available, ultralytics 8.4.123, venv at
`D:\RoadSentinel\server\ai-service\venv`.

```bash
python train.py --dataset vehicle --model-size n --epochs 100
```

### 4. Validate against the failure, not the metric

mAP on a same-distribution val set is what produced 0.90 while the model boxed
a guardrail. The acceptance test is the **Busay night clip**:

```bash
python testing/annotate_video.py clip.mp4 --out after.mp4
```

Compare against the pre-training baseline recorded above. What must improve:

* `truck` count falls sharply — 326 on a night road is not plausible
* median confidence on real vehicles rises above 0.36
* **no box on the guardrail at or above 0.50**

A higher mAP with the guardrail still boxed is a **failed** run.

## Open items

* ⚠️ **Not enough negatives yet.** The single available clip yields only **12**
  background frames from 2 confirmed phantoms — against 11,493 training images,
  that is 0.1%, far short of the 10–20% the literature calls for. The barrier
  will be under-represented and may survive retraining.
  **What is needed: more night footage of this road, especially with an empty
  carriageway.** Ten minutes of quiet-hour recording from each camera would
  supply several hundred true background frames of the exact scene. This is the
  highest-value thing a human can contribute to the next model.
* 🟡 **Unverified — needs the Roboflow API key.** No external dataset has been
  downloaded; `acquire_datasets.py` has not been run end to end.
* 🟡 **Unverified — no training run has been performed.** The dataset audit and
  the phantom identification above are measured and confirmed; nothing in the
  training or post-training sections has been executed.
* The `bicycle` class has zero instances. Either source data for it or drop it
  to 4 classes — a declared class with no examples can only emit noise.
* Server-side mitigation, not a cure (2026-11-29): the tracker now only
  CONFIRMS a track — and only confirmed tracks are counted, boxed or posted —
  once it has a measured speed and its centre has travelled a quarter of its
  box's short side, at least 12 px (`TrafficDetector.CONFIRM_FRAMES`). Boxes
  down to 0.30 may extend a track but never start one (`TRACK_CONF`), because
  real cars at night hover around 0.5 and were tracked one frame at a time.
  Replayed on four 5-minute night recordings from 2026-11-28, the barrier, a
  pole, tyres, gates, a house and the camera's own on-screen clock no longer
  count. Still wrong: pedestrians are boxed as vehicles and some do confirm,
  and a vehicle the model sees in only 1-2 frames is not counted (no speed is
  possible). Both need retraining; these negatives remain the real fix.
