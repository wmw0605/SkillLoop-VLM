# Assumption Ledger — Six Atomic Robot Executors
<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Whether `Pick` and `Place` remain a combined action | Add separate `pick` and `place` actions while retaining `pick_and_place` compatibility | interface | default |
| A-002 | Meaning of `Pull` for a parallel gripper | Grasp the target, drag it horizontally along a normalized direction, then release | semantic | default |
| A-003 | Meaning of `Rotate` | Grasp the target, rotate the end effector about world Z by the requested angle, then release | semantic | default |
| A-004 | Meaning of `Push` | Contact the target at a configurable height with a closed gripper and translate horizontally along a normalized direction | semantic | default |
| A-005 | Meaning of `Press` | Approach vertically, descend by a configurable travel distance, hold, then retreat; force is metadata because the controller is position controlled | semantic | default |
| A-006 | State shared between separate `Pick` and `Place` calls | Executor records the held target after `pick`; only `place` or `open_gripper` may clear it, and other manipulation actions are rejected while it is held | interface | default |
| A-007 | Verification threshold | Contract tests check schemas, state transitions and waypoint relationships; MuJoCo effect tests require cube translation, destination proximity, yaw change and button compression | semantic | default |
| A-008 | Skill catalog location | Store the executable catalog inside this repository and make the planner use it by default | interface | default |
| A-009 | Common approach orientation | Use a fixed top-down quaternion for all six actions; rotate applies right-handed world-Z yaw from that pose without lifting and retains the rotated pose during retreat | semantic | sweep |
| A-010 | Interpretation of push distance | `distance` denotes intended target-center displacement; contact begins 0.04 m behind the perceived center, so the end-effector contact stroke is `distance + 0.04 m` | semantic | sweep |
| A-011 | Six-action plan schema | Labels must exactly match perception; positions are world-frame metres, directions are 2D/3D vectors with non-zero XY, distances are positive metres, and rotation angles are non-zero degrees | interface | sweep |
| A-012 | Grasp backend for new atomic actions | The six atomic actions use point-based poses; the existing `pick_and_place` compatibility action alone retains GraspNet/SAM2 and injected execution disturbances | semantic | sweep |
| A-013 | Target state inside one authored plan | After place, push or pull, update the in-memory target coordinate using the commanded effect; do not run perception between atomic steps | semantic | sweep |
| A-014 | Manipulable target set | Label-based atomic actions use the existing non-container pickup target set; plates, trays, bowls, baskets and generic containers remain placement references | semantic | sweep |
| A-015 | Negative clearance behavior | A negative `min_grasp_clearance` disables the table-height floor for atomic actions, matching the existing CLI contract | interface | sweep |
| A-016 | Coordinate and height semantics | Target coordinates are end-effector waypoints; the default floor is `table_z + 0.02 m`, while approach, retreat and transport heights may raise commanded Z values for collision clearance | semantic | sweep |

## Notes

- **A-002** — Pulling without a hook is implemented as grasp-and-drag, which is executable with the existing two-finger gripper.
- **A-005** — The MuJoCo models expose position actuators rather than a calibrated wrist force sensor, so `force_threshold` is validated and recorded but cannot be closed-loop controlled.
- **A-007** — Object-level checks run in deterministic MuJoCo scenes. They validate the implemented physical effect in simulation, not real-robot reliability.
- **A-013** — Commanded updates prevent later steps from using the original stale coordinate. Physical deviations are handled only by the existing post-plan visual evaluation and replan loop.
