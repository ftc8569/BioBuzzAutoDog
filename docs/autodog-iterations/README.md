# Auto dog: every iteration so far

The auto dog finds balls with a camera, tracks them on the field, and drives the robot onto
them. This folder holds the record of how it got to its current state: the history from the
commits, the tuning session of 2026-12-02 step by step, and the screenshots and clips that
show each step.

- `screenshots/` before and after images, made from the recorded camera frames
- `clips/` short videos, made from the same frames
- `data/` the tuned values, the review of the latest run, and the script that made the
  screenshots and clips (`make_screenshots_and_clips.py`, run from `python/`)

The raw recordings are in `python/runs/` (not in git: about 40 MB per minute).

## Where the history comes from

The commit history of `ftc8569/BioBuzzAutoDog` (this repository) and of the auto dog files in
`ftc8569/2026-BioBuzz` (branch `autodog-limelight`), plus the work of 2026-11-30 and
2026-12-02 that is not committed yet. The first commit here is from 2026-09-20 and brought in
code that already existed, so anything older than that is not in the history and is not
described here.

## History

| Date | Commit | What changed |
|---|---|---|
| 2026-09-20 | `57b3ca9` | A teammate's vision code for DECODE (green and purple balls) is committed: `vision.py`, `ballDetect.py`, the Luxonis tracking script, the trajectory script, the robot vision files and the auto dog design document (`docs/ftc-auto-dog.pdf`). |
| 2026-09-20 | `fe9bd3d` | `SimpleBallTracker.py` and the chessboard calibration scripts with 25 calibration images. |
| 2026-11-11 | `2748685` | The design document is implemented as `python/autodog/`: projection of a pixel to the floor, gating, a Kalman filter per ball, association, target choice, a simulator, and tests. BIOBUZZ colors (yellow POLLEN, red and blue NECTAR) are added. The tracker runs on a laptop that reads the Limelight stream and sends the target to the robot over UDP. |
| 2026-11-11 | `404d33b` (robot) | "Auto Dog Chase" TeleOp on the robot, driven by the laptop tracker. |
| 2026-11-16 | `1f077be`, `f029609` (robot) | Camera calibration from a video stream, so the Limelight can be calibrated. |
| 2026-11-18 | `6a13f42` | A recorded tracker run (`tracker_golden.txt`), so that a Kotlin port can be checked against the Python tracker frame by frame. |
| 2026-11-18 | `76c6095` (robot) | The whole auto dog moves onto the robot: a global shutter webcam on the Control Hub, with the detector and the tracker ported to Kotlin. The laptop is no longer needed to chase. |
| 2026-11-30 | not committed | Camera study: which lens and which tilt see the most floor (`autodog/fov_study.py`; result: a 120 degree lens, 0.30 m up, 35 degrees down). The detector and tracker are put in the loop of the 3D match simulator (`autodog/simserver.py`), with a rendered robot camera. Steeper tilts of 60 to 80 degrees are tested there and found worse. |
| 2026-12-02 | not committed | The global shutter camera is plugged into the laptop and the detector is tuned on real balls. See the next section. |
| 2026-12-17 | not committed; `6090bf1` and later (robot, branch `autodog-command-architecture`, local) | A ball in daylight is found in only 39% of frames. `autodog/iterate.py` is added: it tunes against every saved recording at once. Yellow gets a second range. The robot code is moved onto the team's `refactor/command-architecture`. See "The session of 2026-12-17". |

## The session of 2026-12-02, step by step

All numbers are from the recorded frames of that evening: indoor light, the camera first on a
table, then on the floor, then on a chair looking at the practice field. "Per frame" means
the average over the frames of the run named in the row.

### 1. The camera runs through the detector and the tracker

`autodog_run.py live --camera 0` opens the camera at 1280 x 720. It delivers about 88 frames
per second, and the detector and tracker take about 5 ms per frame on the laptop. The
calibration in `python/camera_calib.json` is the same one the robot code uses.

A recording is added (`--log runs`): every tick as a line of JSON, and a camera frame every
30 ticks.

Found by looking at the first recording: there were no balls in view. The detections were a
wooden table, a laptop screen and a red object. See `screenshots/01-bench-table-no-balls.jpg`
and `clips/01-bench-table-before-after.mp4`.

### 2. Yellow range from labelled balls

22 POLLEN, 4 blue NECTAR and 1 red NECTAR were labelled by hand in the frames that show the
field, and the thresholds were searched against them.

| Yellow | Before | After |
|---|---|---|
| Hue | 18 to 38 | 24 to 36 |
| Saturation minimum | 100 | 70 |
| Labelled balls found per frame (of 22) | 8.9 | 10.6 |
| False blobs per frame, field view | 2.9 | 1.0 |
| False blobs per frame, wooden table | 20.5 | 10.0 |

The balls sit at hue 23 to 32 and the wood at 13 to 26, so the lower limit moved up.

### 3. The bright-side check

False detections stayed on the wooden chair, the orange floor tiles, a person's jeans and a
vending machine. They have the hue of a ball. What they do not have is a lit side. The
detector now also needs the brightest part of a blob (the 90th percentile of V) to reach a
level per color.

| | Real balls per frame, before to after | False blobs per frame, before to after |
|---|---|---|
| Yellow (22 labelled) | 9.9 to 9.9 | 1.2 to 0.4 |
| Blue (4 labelled) | 0.2 to 0.8 | 2.0 to 0.3 |
| Red (1 labelled) | 1.0 to 1.0 | 0.3 to 0.03 |

See `screenshots/05` to `08`: every detection over 60 frames, drawn on one image, for each
stage of the detector.

### 4. The ball memory and the chase modes

Measured on a recording: the target changed about 35 times a minute, because a track lived
about 0.6 s before it died and came back under a new id.

Added in `autodog/targeting.py` (and `Targeting.kt` on the robot):

- a map of balls, each under its own id, that keeps a ball while it is hidden
- six chase modes: closest ball, POLLEN, NECTAR, and the closest group of each
- a group is chased at its center beyond 1.0 m, and ball by ball closer in
- the aim changes only for something closer by 0.25 m

Also added: the 2D field map (`MapView`), `autodog.review` (reads a run and lists where the
aim jumps and where the robot does not close on a ball), and the test stream from the robot
(`AutoDogStream.kt`, `autodog_run.py watch`).

### 5. Piles of balls

Balls that touch merge into one blob that is not round, so a pile was not detected at all.
For yellow, such a blob is now kept as one detection at its center if it is big, solid and
not a long strip. Red and blue are left off, because a blue tool on the floor passed the
test. The red rings in `screenshots/04-field-view-final.jpg` are piles.

### 6. Too much picked up again

With people standing in the view, the BIOBUZZ sign (yellow), a blue tool, a blue jacket and a
hand were detected. See `screenshots/09` and `10`. The values were tightened on those frames:

| Value | Before | After | Why |
|---|---|---|---|
| Yellow saturation minimum | 70 | 78 | the sign is paler than a ball (median 82 against 114) |
| Yellow bright-side level | 170 | 205 | the chair reaches about 190, a ball 215 or more |
| Red saturation minimum | 120 | 140 | skin and the chair are below 140, a red ball is above 165 |
| Blue hue minimum | 100 | 107 | the tool is at hue 101, a blue ball at 108 to 113 |
| Blue saturation minimum | 100 | 140 | the tool is at 112, a blue ball above 169 |

| Per frame, 120 frames with people in view | Before | After |
|---|---|---|
| Yellow on the field | 8.7 | 6.3 |
| Yellow false | 0.99 | 0.09 |
| Red on the field / false | 0.98 / 0.17 | 0.94 / 0.02 |
| Blue on the field / false | 1.6 / 0.41 | 0.94 / 0.14 |

The cost is in the far balls: fewer of the small, washed-out ones across the field are
found. That was accepted, because the goal is the closest ball.

### 7. The last jumps

Two causes were left.

- The program was told the camera is 0.28 m up and tilted 28 degrees down, but it sat on a
  chair. Balls several meters away were placed 0.3 to 0.6 m from the robot and then removed
  as "under the robot". The live window now runs with the fitted estimate, 0.46 m and 21.5
  degrees. The fit is rough (about 4 degrees and 7 cm of spread).
- A nearer ball that was detected only now and then came and went, and took the aim with it
  each time. A hidden ball is now kept for 1.5 s (was 0.6 s), and a ball found again within
  0.25 m (was 0.15 m) is the same ball.

| Run | Aim changes per minute |
|---|---|
| Before the ball memory | about 35 |
| Ball memory, wrong camera height and tilt | 11 to 25 |
| Estimated height and tilt | 12 |
| Longer memory (the latest run, 44 s) | 0 |

`clips/04-camera-and-2d-map-latest.mp4` shows the camera next to the 2D map for that run.
`data/review-latest-run.json` is the full review.

### 8. The simulator gets the same room

So that the same problems can be worked on without the real camera, the 3D match simulator
(`ftc-biobuzz-sim`) now has the practice room of the footage, and a camera look matched to
it. In the simulator's camera panel: Room "Practice room" and Image "Like the footage" (both
are the defaults).

- The room: the checkered vinyl floor, wooden chairs, a wooden table and rails, people in
  jeans, dark trousers and khaki standing at the field wall, the pale yellow sign, a light
  blue tool, red bags, a vending machine with a lit blue front, and spare balls outside the
  wall. The colors are sampled from recorded frames.
- The camera look: softer, noisier, less saturated, with the real camera's slight green
  cast.
- The simulator's detector is now the tuned one, the same as the laptop's live mode.
  `python -m autodog.simserver --default-colors` runs the untuned one, and `--save DIR`
  keeps the frames the detector saw.

How close it is, measured by running the same detector on both (median, with the 10th to
90th percentile range for the real balls):

| Ball, through the camera | Real footage | Simulator |
|---|---|---|
| Yellow hue | 26 to 30 | 27 |
| Yellow saturation | 98 to 134 | 126 |
| Yellow brightness / bright side | 143 to 198 / 215 to 249 | 165 / 224 |
| Red saturation | 165 to 181 | 151 |
| Red brightness / bright side | 127 to 141 / 163 to 186 | 139 / 182 |
| Blue hue | 108 to 113 | 117 |
| Blue saturation | 169 to 215 | 164 |
| Blue brightness / bright side | 112 to 136 / 156 to 204 | 167 / 203 |

Yellow matches. Red is a little less saturated than the real ball and blue is a little
brighter and bluer, so the red and blue thresholds are not yet safe to tune in the simulator.

What it reproduces: the tuned detector loses the small far POLLEN, as on the real field; a
blue robot and the vending machine are taken for blue NECTAR by the untuned detector; piles
merge into one blob. See `screenshots/14-sim-practice-room-before-after.jpg`.

What it does not reproduce yet: the wood is not picked up as POLLEN as often as the real
table and chair were, and the number of false detections was not counted against the
simulator's known ball positions. Before the simulator is trusted for a tuning decision,
check that decision against a recorded real run.

## The session of 2026-12-17

The camera was plugged into the laptop in a different room, in daylight, lying upside down on a
table with one POLLEN in front of it.

### 9. A fogged lens

The first recording (`runs/20261217-120430`) had no ball in it and was blurred: the sharpness
score (variance of the Laplacian) was 6, against 400 to 600 in every recording of 2026-12-02.
A few minutes later it was 117 on the same kind of scene, so it was most likely condensation.
Nothing was tuned from that run. It is kept as a test: half the frame is dark blue clothing, and
the detector reports no ball in any of its frames.

### 10. The ball in daylight

Second recording (`runs/20261217-121141`): one still POLLEN, a still camera. The detector
reported it in 39% of frames, and the tracker made 6 tracks out of the one ball.

The cause is the color. In this light the ball reads hue 20 to 26 (median 23) at saturation
about 208. The range of 2026-12-02 starts at hue 24 and was made on balls of saturation 98 to
134. About a third of the ball's pixels passed, the blob was a ragged part of the ball, and it
passed or failed the roundness check from frame to frame.

autotune could not help: it needs the camera's height and tilt, and one ball in one place does
not give them. It has never trusted its mount fit on a real recording.

### 11. Tuning against every saved recording at once

`python -m autodog.iterate` treats each saved run as a test. A still recording gets a
`truth.json` from `iterate label` (checked by eye in `iterate/labels.jpg`). Every other run is
held to what the accepted tuning finds in it. `iterate tune` loosens one threshold at a time,
and keeps a step only if it finds more labelled balls, loses nothing and adds no pickups in any
run.

What it found, on 40 frames from each of 10 runs:

- Every simple change is refused. Yellow hue from 24 down to 23 adds 32 pickups in one run of
  2026-12-02; saturation 78 down to 68 adds 69; the bright-side level 205 down to 195 adds 8.
- A second yellow range, hue 21 to 23 from saturation 190, finds the ball in 40 of 40 frames
  (3 of 40 before) with 87% of its pixels in range.
- That range adds 33 pickups in the 320 frames of 2026-12-02 (1 to 9 per run, at most 2.6% of
  a run's yellow detections). All 33 were looked at: every one is a real POLLEN that the old
  range missed, in shadow next to the robot or at the edge of a pile
  (`screenshots/16-new-pickups-are-balls.jpg`). No wood, no HIVE sign. So the change was
  accepted with `--allow 0.03`.

| | Before | After |
|---|---|---|
| Labelled ball found, sampled frames of `121141` | 3 of 40 | 40 of 40 |
| Live, frames with a detection | 39% (1755 frames) | 100% (1292 frames, run `122056`) |
| Live, spread of the ball's pixel position | 4.2 px, 3.9 px | 2.5 px, 2.5 px |
| Pickups in the run with no ball (`120430`) | 0 | 0 |
| Red and blue | unchanged | unchanged |

See `screenshots/15-daylight-ball-before-after.jpg` and `17-old-room-before-after.jpg`. The
numbers of the search are in `data/iterate-2026-12-17.json`.

The robot's detector has the same second range (`yellowSatHMin`, `yellowSatSMin` in
`AutoDogVision`), with a test.

Not shown by this: the live run still made 4 tracks from the one ball. The camera was not at
the height and tilt the tracker was told, so the ball was placed 3.3 m away near the horizon,
where one pixel is several centimeters. That needs the camera on the robot to judge.

### 12. The robot code on the team's new structure

The team's newest code is `refactor/command-architecture` (2026-12-16, 35 commits ahead of
`main`, which has not moved since October). The auto dog was merged onto it as the local branch
`autodog-command-architecture`. `RobotLocationSubsystem` is gone there, so the auto dog reads
its pose through a new `ChaseOdometry` from the same Pinpoint localizer as the team TeleOp.
184 tests pass and the app builds. One thing changed in behavior: the refactor corrects the
Pinpoint heading, which is clockwise-positive on this robot. The old auto dog read it raw and
would have turned the wrong way.

### 13. One close ball, one track

Third recording of the day (`runs/20261217-143602`): the camera on the floor, no ball in view.
The detector reported a red ball in 87% of frames. It is a red label on a bucket, 6 px in
radius. The tracker rejected it every time, because it is above the horizon and so cannot be a
ball on the floor; nothing was tracked or chased. No change was made for it.

Then the 4 tracks from the one still ball of step 10. Measured over all saved runs, from one
frame to the next:

| Radius of the blob | Sightings | Movement of its center |
|---|---|---|
| under 5 px | 6155 | 0.39 px |
| 5 to 8 px | 25671 | 0.46 px |
| 8 to 12 px | 8175 | 0.53 px |
| 12 to 20 px | 2060 | 0.59 px |
| 20 to 40 px | 101 | 2.0 px |
| 40 to 100 px | 1633 | 1.8 px |

The tracker assumed 1.5 px for every blob. That is generous for a far ball and too little for
the close one (2.5 px over the whole of run `122056`, which includes slow drift), so about one
sighting in five of the close ball fell outside its track's gate and started a new track.

The pixel noise is now at least 4% of the blob's radius (`pixel_sigma_per_radius`), which
changes nothing under 37 px of radius: a POLLEN more than about 0.4 m away.

| Replay of the recorded detections | Before | After |
|---|---|---|
| Tracks from the one still ball, run `122056` | 4 | 1 |
| Tracker golden run (no radii) | passes | passes, unchanged |

The robot's tracker has the same change (`pixelSigmaPerRadius`), with the same test; 185 tests
pass there. Run logs now carry the radius of each detection, as the robot's stream already did.
Not checked live: no ball was in front of the camera at the time.

### 14. A view that says where to move

`python autodog_run.py guide` marks every ball, picks the closest and says which way to move:
"TURN RIGHT 20 deg", "FORWARD 0.80 m", "AT THE BALL". Next to the camera image is a view from
above with the balls and an arrow to the chosen one. Keys 1, 2, 3 choose any ball, POLLEN or
NECTAR; r turns the image when the camera is upside down. `--run runs/<run>` replays a saved
feed and `--save x.mp4` records the window.

It needs no camera height or tilt, so it works with the camera in the hand or on the floor,
where the tracker's floor projection does not (a camera lower than the ball's center sees the
ball above the horizon and rejects it). The direction comes from where the ball is in the
image and the distance from how big it looks. The distance is therefore coarse, and too large
for a ball that is partly hidden or in a pile. It is a bench tool; the robot still uses the
tracker.

See `screenshots/18-guide-view.jpg` and `clips/guide-still-ball.mp4` (run `122056` replayed:
the ball 0.23 m away, 20 degrees to the right).

### 15. A ball cut off by the edge of the image

When the robot is about to reach a ball, the ball slides out of the bottom of the image. The
detector put the center in the middle of the part still in view. Measured on the frames of run
`122056`, by cropping the image so that the edge cuts the ball:

| Share of the ball cut off | Center error before | After |
|---|---|---|
| 40%, bottom edge | 18 px | 5 px |
| 60%, bottom edge | 33 px (3 of 22 frames lost) | 5 px (none lost) |
| 60%, side edge | 34 px | 10 px |
| 80%, side edge | lost in all 22 frames | 17 px, none lost |

The detector now fits a circle to the part of the outline that is away from the edge
(`_uncut` in `detect.py`, `CutBall.kt` on the robot). The radius comes back as well: 0.94 of
the true one at 60% cut, against 0.53 before. A ball more than about 70% below the bottom edge
is still lost. A ball that is 20% cut got slightly worse (0 to 3 px).

### 16. A crash at the end of every run

Every recording of this day ended with a segmentation fault. The camera was released while the
reader thread was still inside a read. The data was complete, so it went unnoticed until the
guide window died at its time limit. `LatestFrameReader.release` now waits for the thread.

### 17. The simulated dog drives around obstacles

In the 3D match simulator the dog drove in a straight line at the ball and pushed against the
HIVE frame until its "stuck" recovery backed it out. It now plans a path with the simulator's
own planner around the HIVE foot bars and legs, the FLOWERS and the other robots, follows it,
and lines up square to the frame for a ball that rests against it
(`src/autodog.ts` in `ftc-biobuzz-sim`, with a test: a ball behind a foot bar is reached
without a stall). The view draws the planned path.

This is in the simulator only. The robot's chase controller still drives straight at the
ball. It could avoid the FIELD elements the same way, since their places are known, but it
has no way to see another robot.

### 18. Balls that are not on the floor

Four rules, each with its own switch, in the Python reference and in the robot code:

| Ball | How it is told apart | Where |
|---|---|---|
| Stacked in a FLOWER | A ball of its color and size right above or below it, about one ball apart. Balls on the floor never look like that from a low camera: one behind another is only a few pixels higher. | Detector (`mark_stacked`, `Stacking`), `drop_stacked` |
| At a FLOWER | Within 0.25 m of one of the four FLOWER centers on the FIELD. | Target choice (`keep_out`, `FlowerZones`), `avoidFlowers` |
| In the air, on a robot, in the HIVE | Its ray meets the floor far behind it, so the blob is more than 1.7 times too big for a floor ball there. Higher than the camera, it is above the horizon and was rejected already. | Tracker (`Rejection.RAISED`), `max_size_ratio` |
| Flying low across the floor | Its track moves faster than 2.5 m/s. It is chased once it slows. | Target choice, `max_chase_speed` |
| Outside the FIELD | Projects outside the FIELD's walls. This was there before (`gate_field`). | Tracker |

The guide view crosses out stacked balls (key f chases them too). It has no FIELD position,
so it uses only the first rule.

What is measured: the stacking rule marks 2 of 1487 detections in the saved runs, none of
which show a FLOWER close up, so that is its false alarm rate on floor balls (0.13%). What is
not: no recording yet shows a FLOWER with POLLEN in it, a ball in flight or a ball in the HIVE,
so all four are tested on drawn images and computed positions only. The size rule and the
FLOWER places both need the camera's height and tilt and the robot's pose to be right. If real
floor balls show up as "raised" in the rejection counts, the mount is wrong. The FLOWER places
are from the FIELD CAD in the simulator, not measured on a FIELD.

### 19. The rules on a real FLOWER

The camera was stood on the FIELD floor looking at a FLOWER with five POLLEN in it, two POLLEN
on the floor next to it, a POLLEN in the HIVE and a red NECTAR in a hand
(`runs/snaps/flower-151.jpg`, not in git).

What the first version did there: the four upper POLLEN merged into one tall blob, which the
detector throws out as a strip, so they were not chased. But in one frame the ball under them
was then alone, had no ball above it, and was chased. And the guide view listed the POLLEN in
the HIVE as a candidate, 1.9 m away.

Changes:

- An upright blob (not round, at least 1.6 times taller than wide) counts as a stack. A ball
  of its color and width right under or on top of it is stacked, and so is an upright clump.
- The guide view leaves out balls above the middle of the image (key h), which are not on the
  floor for a camera that is level or tilted down. The robot does not need this: it rejects
  them by projection and by size.

On that frame now: the stack and the two balls at the foot of the FLOWER are left alone, the
POLLEN in the HIVE is left alone, the POLLEN on the floor is chosen (0.36 m, 24 degrees left)
and the NECTAR is the next candidate. See `screenshots/19-flower-stack-left-alone.jpg`.

One of the two balls at the foot may be on the floor in front of the FLOWER, not in it. It is
left alone because it is right under the stack. On the robot the 0.25 m zone around the FLOWER
leaves it alone as well.

In the frames of 2026-12-02, which show floor balls only, 3 of 1453 detections are marked as
stacked (2 before this change).

### 20. The guide view on the FIELD: inconsistent, then jittery

With the camera propped on the FIELD floor, three things were wrong in the guide view. Each was
measured on frames recorded at that moment.

| What was seen | Cause | Change | Before | After |
|---|---|---|---|---|
| The floor ball in plain view was often not chosen | The "above the horizon" rule judged the ball's center, and a camera on the floor looks at the middle of a ball. And floor balls in a row, seen from above, looked like a stack. | The rule judges the ball's lowest point and is off unless key h asks for it (the camera was tilted up 15 degrees, which puts far floor balls above the horizon as well). Balls of a stack must be the same size (0.85 to 1.18). The chooser stays on its ball for 12 frames when it drops out. | chosen in 58 of 94 frames | 94 of 94 |
| Circles pulsed and the numbers flickered | The radius of a ball that the image edge cuts off moves by up to 15 px between frames, and everything was drawn from single frames, 88 times a second. | Each ball is the running average of its sightings (`Smoother`). The text changes only when the value moved by 2 degrees or 4 cm. | radius 14.4 px, distance 14.8 cm between frames (95th percentile); 31 text changes in 129 frames | 2.4 px, 2.5 cm; 0 text changes |
| No way to tell a sure ball from a doubtful one | | Each ball shows a confidence: share of recent frames that showed it, times how round the blob is, times how steady its size is. | | 95% for a ball in the open, 45% for one cut off by the edge |

The confidence is a score to compare balls by. It is not a measured probability: nobody has
counted how often a "45%" ball turns out not to be a ball.

The smoothing is in the guide view only. The robot's tracker has its own filter, and since step
13 it expects more pixel noise from big blobs.

### 21. A diagnostics TeleOp with a web page

"Auto Dog Diagnostics" (robot repo, `AutoDogDiagnosticsTeleOp.kt`) runs the camera, the detector,
the tracker and the target choice as "Auto Dog Chase" does, and never commands a motor: it does
not construct the drive or the intake, so the robot can be pushed around by hand. It serves a
page on port 8570 (`http://192.168.43.1:8570`): the camera with the blobs circled, the field map
with tracks, aim, robot and FLOWER zones, the rejection counts, frame rate and latency, and an
input for every detector threshold that applies at once.

From the laptop, `python -m autodog.robotweb` reads and writes the same server:

```
python -m autodog.robotweb show                  # the robot's thresholds next to the laptop's
python -m autodog.robotweb pull --frames 80      # save a run from the robot's camera into runs/
python -m autodog.iterate label runs/<run>       # only if the robot and the balls stood still
python -m autodog.iterate tune --apply
python -m autodog.robotweb push                  # send the tuned thresholds to the robot
```

A pushed value lasts until the OpMode stops. To keep it, it has to go into the defaults of
`AutoDogVision`.

Tested on the laptop only: the real server with drawn frames through the real detector and
tracker, with `show`, `pull` and `push` against it and the page rendered in a browser. Not run
on a robot: the camera, the cost of encoding frames for the page, and the page over the robot's
Wi-Fi are unknown.

### 22. The venue's light

The question: how to make the colors hold under any venue's lights. Two things were measured
on the saved footage.

**Rescaling each frame to the grey floor tiles does not do it.** The idea was that the tiles
are neutral and always in view, so a frame could be scaled until they come out the same grey.
But between the evening of 2026-12-02 and the daylight of 2026-12-17 the hue of a POLLEN
barely moves (26 to 27 against 25) and the scaling leaves the real difference, the
saturation, where it was (about 148 against 190 to 208; after scaling 133 to 140 against
185). And in the footage of 2026-12-02 the lower part of the image is the hall floor, not
tiles, so the reference was wrong there.

**The camera changes the picture itself.** On 2026-12-17, grey surfaces in the lower part of
the image:

| Run | Blue / green | Red / green | Brightness (range within the run) |
|---|---|---|---|
| `121141` table | 0.891 | 1.022 | 130 (124 to 139) |
| `122056` table | 0.880 | 1.008 | 128 (126 to 130) |
| `143602` floor | 0.972 | 0.923 | 141 (106 to 143) |
| `151959` FIELD | 0.929 | 1.005 | 183 (158 to 187) |
| `152728` FIELD | 0.936 | 1.007 | 140 (136 to 161) |

The two FIELD runs are the same floor under the same lights minutes apart, and differ by 30%
in brightness. That is the camera's automatic exposure and white balance following what is in
view. The robot code left both on automatic.

The fix has two parts:

1. The robot holds the camera's exposure, gain and white balance (`CameraLock.kt`, on by
   default): about 1.5 s after the stream starts it reads back what the camera chose and
   holds it, or holds values that are entered. The picture then stays the same as the robot
   turns.
2. The thresholds are set once for the venue with the diagnostics page and
   `python -m autodog.robotweb` (step 21), which takes a few minutes with balls in view.

Not known: whether this camera offers the three controls through the Control Hub. The lock
reports each one it cannot set. The table rows are from another room than the FIELD rows, so
only the two FIELD rows compare like with like.

### 23. The ball at the foot of the FLOWER, again

The guide view ran for 35 minutes on the FIELD and recorded itself (`runs/guide-153514.mp4`, not
in git). Detection was steady. But from that camera position the ball chosen for long stretches
was the one in the foot of the FLOWER: the balls above it were hidden in part by the FLOWER's
ribs, so they were neither round blobs nor one tall blob, and nothing marked the foot ball as
part of a stack.

Two cues were measured on the raw frames of run `152728` and on the floor balls of 2026-12-02:

| Cue | Balls at the FLOWER | Floor balls |
|---|---|---|
| Green frame around the ball | 0.05 to 0.22 of the window | 6.8% of them have as much | 
| The ball's own color filling a column two balls tall above it | 64% | 0.4% (12% for a floor ball that lies right under the FLOWER in the image) |

The green cue does not separate them and was dropped. The color column is now a third stacking
rule (`column_above`, `Stacking.columnAbove`). With all three rules a ball at the FLOWER is
marked in about 60% of single frames, and a floor ball right under the FLOWER in the image in
10%. So from the picture alone this stays unsure. The guide view decides by what most recent
frames say. The robot does not depend on it: it leaves alone every ball within 0.25 m of a
FLOWER's place on the FIELD (step 18), which needs the robot's position and not the picture.

Floor balls of 2026-12-02 marked as stacked: 6 of 1453.

### 24. The chase as a step in an autonomous routine

Robot repo, commit `2971c3b`. The team's autos are NextFTC command sequences around Pedro paths.
The dog is now one more command in such a sequence:

- `ChaseBallsCommand` claims the follower and the intake, as a path command does, so the two
  cannot both drive. While it runs, the chase controller's output goes to the follower's manual
  drive; no path is planned. When it ends, the drive and the intake are stopped and the next
  path starts from a clean follower.
- `DriveToPoseCommand` follows a path that is built when it starts, from wherever the chase left
  the robot.
- It chases only balls inside an allowed rectangle (default: the robot's own half, 0.30 m back
  from the center line and 0.15 m from the walls), and ends on the first of: 8 s used, 3 balls
  collected, nothing to chase for 2 s, or the robot more than 0.15 m outside the rectangle.
- Two test autos, "Auto Dog TEST: red preload, chase, park" and the blue one: the preload-park
  routine with a chase between the shot and the park, and 8 s kept back for parking.
- The two TeleOps and the autos share one pipeline class (`AutoDogPipeline`).

Three small hooks were added to the team's own auto classes (`initializeExtras`, `afterShot`,
`releaseAuto`); their defaults leave the existing autos as they were, and their tests pass.

231 tests pass and the app builds. None of it has run on a robot. Not known until it does:

- that the follower's manual drive turns the wheels the way the chase controller means
  (forward, left, counterclockwise);
- that the pose in an auto and the camera agree on the frame and on the heading's sign;
- that low x in Pedro's frame is red's half; this was read off the existing parking poses;
- the hand-over on hardware, and whether 8 s is enough to park;
- "collected" is a guess: a ball that was within 0.35 m of the robot and is then gone. The
  intake reports nothing. The time budget is the limit to rely on.
- The camera lock settles during the preload shot, because an auto has no loop in init.

## Current values

On the laptop they are in `python/autodog_tuned.json` (a copy is in `data/`). On the robot
they are the defaults of `AutoDogVision` and `AutoDogTuning`.

| | Yellow | Red | Blue |
|---|---|---|---|
| Hue | 24 to 36, and 21 to 23 from saturation 190 | 0 to 8 and 170 to 180 | 107 to 125 |
| Saturation minimum | 78 | 140 | 140 |
| Brightness minimum | 90 | 70 | 40 |
| Bright-side level | 205 | 135 | 115 |
| Piles kept | yes | no | no |

## What is not proven yet

- Nothing has run on the robot. The robot code builds, and its 139 tests pass on a laptop.
- Yellow is from two rooms: one evening, and one ball in daylight. Red and blue are from the
  evening only, red tuned on one ball and blue on four. Expect them to need the same treatment
  in daylight.
- The heading sign and drive directions on the team's new code are untested on the robot.
- The camera was never at a measured height and tilt, so no distance on the map has been
  checked with a tape measure.
- The fit of the camera's height and tilt from ball sizes is tested on drawn images only.
- The robot aims at where a ball is, not at where a rolling ball will be.

## The next iteration

1. Mount the camera on the robot and measure its height and tilt.
2. Upload the robot code and run "Auto Dog Chase" with the laptop on the robot's Wi-Fi:
   `python autodog_run.py watch`.
3. `python -m autodog.review runs` on that recording. For colors, put red and blue NECTAR and
   POLLEN still in front of the still robot, record, `python -m autodog.iterate label` that
   run, then `python -m autodog.iterate tune`.
4. Add a section to this file with the numbers, and rerun
   `data/make_screenshots_and_clips.py` for the new run.
