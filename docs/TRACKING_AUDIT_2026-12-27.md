# Tracking audit and correction of weak-event attribution

Baseline: commit `3cfaca939ef117071c1f880652e6ac3384e380d9`.
This audit separates confirmed implementation defects, registration experiments
and limitations of the physiological evidence. Original recorded tables remain
archived; no source images, RAW, complete signal banks or new recordings are
included in this update.

## Confirmed defects and fixes

| Finding | Evidence | Fix |
|---|---|---|
| Search-border rejection | A static visible template was valid at frame0 but lost at frame1 when only its search margin crossed the image border | Clip the search crop, preserve its actual origin, and distinguish physical image edges from exhausted search range |
| Invalid K contribution | An invalid bilinear corner with weight1/1024 passed the old weight>=0.999 test | Require weight exactly1; OpenCV's quantized bilinear coefficients represent this sum exactly |
| Resize coordinate convention | Rotation lifted by dividing translation alone omitted OpenCV resize pixel-center offsets | Transform ROI centers into the actual small-image grid and conjugate the affine map back |
| Source event attribution | All reported4/15 tracked windows were already positive before the added3% change | Report baseline, changed and new candidates separately; new source candidates were0/15 |

The exact-contributor fix still accepts an invalid neighbouring corner when its
interpolation coefficient is zero. Current missing measurements are never filled.
Resize error was zero for pure translation and up to0.111 stored-grid pixels
at3 degrees and scale0.25 in the numerical proof. It was not the main source
of global registration losses. These fixes retain the current tracker model,
thresholds, memory settings and default AS3 pipeline.

## Why global transport lost regions

Instrumentation exactly reproduced the old source tracks and all1080 rows of
the forced-global diagnostic. All620 rejections in that constructed diagnostic
were forward/backward inconsistency above0.75 pixels; there were no ECC
exceptions. Correlations near0.9999 coexisted with inaccurate positions.
Thus high ECC correlation is not calibrated positional confidence.

The compact ROI support makes these smooth intensity fields poorly constrained.
Additional differences: the radius floor gives48 full-grid pixels of support
at128 resolution versus38 at256; and one ROI's large forward/backward error
rejects the common model for every ROI. Those are model/policy choices, not
automatically bugs. Reducing the support or accepting each ROI independently
did not establish a safe improvement. A translation-only shortcut increased
coverage but accepted more positions with known error>0.75 pixels. Thresholds
were therefore not relaxed.

Full-image context improved a local prototype on known rigid translations and
rotations, with unchanged acceptance thresholds. A separate larger65x65 local
template improved numerical local acceptance for V2 in the first two source
recordings. These prototypes are **not enabled by this fix**. Their aggregate
coordinate tests are included for transparency, including negative conditions.

When a small patch moved independently of the global image, global-only
positions could be badly wrong despite passing registration checks. The
full-context prototype accepted wrong positions in about95% of its accepted
global-only V2 observations in that specific constructed condition. Automatic
local verification handled that condition much better. Model-only transport
must remain explicitly labelled; the example already excludes it by default.
More numerical local acceptance in source videos does not establish correct
vessel identity without independent annotations.

The larger-template prototype passed local numerical checks in100% of V2 frames
in all three recordings, versus0.8%,80.9%,100% in the old bounded tracker.
That is acceptance, not independent anatomical accuracy. On a final frozen
automatic-tracking check with new motion/noise seeds, all visible positions were
accepted and no error exceeded0.75 pixels, but rotation P95 worsened from0.305
to0.543 pixels. The same three source references were reused; they are not new
tissues. Source3% probes still produced no new V2 candidates. These negative
results prevent claiming improved small-vessel perfusion sensitivity.

## Correct interpretation of added weak events

For source123545 V1: baseline4/15, changed4/15, **new0/15**. The earlier wording
suggesting four recovered weak changes was incorrect. The other eligible source
areas also yielded no new candidates. See the [attribution table](../benchmarks/recorded/2026-12-27-audit/SOURCE_EVENT_ATTRIBUTION_SUMMARY.csv).

The controlled3% two-frame case remains valid within its analytical model:
baseline0/24, changed/new23/24 in both trackers. It is not a physiological result.
The old primary V2 positions were identical between tracking modes, so that
case mainly tested their shared local tracking path.

Availability also needs two denominators. In forced-global replay, research
had2.92% own ready post-warmup samples but0% after intersecting both trackers'
masks. The bounded tracker had0% own readiness. Neither was ready at the event
time. Zero event hits there are not an estimate of zero sensitivity.

## Verification and limits

The regression tests cover clipped searches on four borders, nonzero versus
zero invalid interpolation weights, and resize affine round-trips at128/256.
The full local suite passed84 tests. Existing running-moment/native checks
remain part of that suite. No dependency or workflow permission change is needed.

Prototype validation used three cached512 intensity references, new deterministic
motion/noise seeds, translations, rotation, independent patch movement and
occlusion. It is an image-coordinate construction, not optical speckle or
exposure physics. Frames and three reference images are not independent
biological replicates. Source data lack independent vessel-position ground truth.
No new native RAW/camera-to-result timing or clinical validation was performed.
