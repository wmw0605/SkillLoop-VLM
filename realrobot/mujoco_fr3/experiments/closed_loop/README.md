# Six-task reproduction and module ablation

`trial_schedule.csv` fixes six tasks, 40 paired seeds, and four conditions (960
planned rows). Every row is `pending`; it is **not** an observed result.

## Conditions

| Name | Segmentation | Skill context | Feedback/replanning |
|---|---|---|---|
| `full` | SAM 2 | Top-4 | enabled, one corrective attempt |
| `bbox_mask` | VLM bounding-box mask | Top-4 | enabled |
| `static_catalog` | SAM 2 | full static catalog | enabled |
| `no_feedback` | SAM 2 | Top-4 | no corrective attempt |

`bbox_mask` leaves GraspNet enabled and changes only the mask source. The
existing `point` grasp backend would change both segmentation and grasp pose
estimation, so it is unsuitable for isolating SAM 2. `no_feedback` still needs
an independent final-state outcome check; a zero replan count is not success.

## Task scenes and physical oracle

Run the pipeline with `--benchmark-task-id 1` through `6`. Task-specific setup
is applied after shared scene randomization and written to `scene_config.json`.
Each completed attempt writes an attempt-specific `*physical_result.json`; its `success` field is
the pipeline's benchmark outcome. The VLM image verdict, when enabled, is
retained separately for diagnostic analysis.

- Task 1: green cube centered on yellow cube, one cube height above it, with
  yellow still on the table.
- Task 2: the same stack check, using the cube farthest from green in the
  *initial* scene as the support.
- Task 3: apple center inside the plate's usable radius and height band.
- Task 4: a real QR image marks the stacking region. Red, yellow, blue and
  green must all be centered on it at consecutive one-cube heights.
- Task 5: a fixed screen is positioned by a seeded segmentation render to
  cover 10–30% of the apple's baseline visible pixels in the global RGB
  camera. Final success requires apple in plate.
- Task 6: a separate free `plate_item` starts in the plate. Final success
  requires apple in plate, item removed, and an observed clear event at least
  0.10 simulated seconds before the apple first enters the plate.

The geometric thresholds are defined in `scripts/benchmark_tasks.py`. These
checks are deterministic final-state criteria, not proof of robust execution.
The task 5 fraction is measured at setup; the screen remains fixed, while
other moving objects can still alter visibility later.

## Required gates before statistics

1. Use the new task-specific setup and physical checks for all six tasks.
   Before a full comparison, add an event scheduler so every condition sees
   the same seeded active disturbance event times and magnitudes.
2. Record the model/version, scene XML hash, skill catalog hash, task prompt,
   seed, exact disturbance event times and magnitudes, every plan and action,
   post-action images, evaluator output, final body poses, and termination
   reason. A completed row needs a run directory with these artifacts.
3. Use the benchmark physical result as the success criterion and retain VLM
   verdicts separately. Without `--benchmark-task-id`, the general pipeline
   still treats an omitted `--vlm-eval-cmd` as success, so that mode is invalid
   for the six-task study.
4. Report successes as counts out of 40 for each task and condition, with
   uncertainty intervals. Compare conditions on paired seeds. Report replan
   counts together with success, execution time, and failure categories.

## Pilot status, 2026-10-13

- Initial pilot failed because X11 display `:1` was unavailable. Headless
  software EGL rendering was verified with the Mesa vendor and surfaceless
  platform.
- A second pilot captured a MuJoCo RGB/depth observation, then stopped at the
  Qwen perception API because the default sandbox had no DNS access.
- An elevated attempt to send the rendered scene image and task text to
  DashScope/Qwen was rejected by automatic approval review. No full-pipeline
  trial or six-task success measurement has completed.
- Four local MuJoCo physical-effect tests passed. They validate low-level
  skill effects, not the six-task closed-loop claim.

Generate the schedule with `python experiments/closed_loop/prepare.py`.
