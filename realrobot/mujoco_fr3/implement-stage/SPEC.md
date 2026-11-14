# Feature Specification — Six Atomic Robot Executors

## Target

Implement executable `pick`, `place`, `push`, `press`, `pull`, and `rotate` actions for the existing MuJoCo manipulation pipeline.

## Inputs

- Structured plan steps produced by the planner.
- Perceived target labels and world-frame target coordinates.
- The existing `FrankaSimController` motion and gripper API.

## Outputs

- `scripts/skill_executors.py`: six-action execution layer.
- Pipeline validation and dispatch support for all six action schemas.
- Project-local skill catalog describing the executable interfaces.
- Unit and MuJoCo integration checks under `tests/`.

## Success command

`python -m unittest discover -s tests -p 'test_*.py' -v`

## Base commit

`5fa55c4561ba467e1589387965b04f94922514b5`

## Scope cuts

- No cloud-model call is required for validation.
- No new learned grasp, motion-planning, or force-control model is introduced.
- Verification establishes command contracts and simulated motion effects; it does not establish real-robot safety or paper-level performance claims.
