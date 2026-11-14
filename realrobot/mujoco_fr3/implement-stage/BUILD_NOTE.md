# Build Note — Six Atomic Robot Executors

| Rung | Feature | Acceptance check (ONE command) | Tier | Status |
|------|---------|-------------------------------|------|--------|
| F0 | Planner schema accepts six atomic actions | `python tests/test_skill_executors.py SkillPlanSchemaTests` | MUST | ✅ |
| F1 | Six-action executor and deterministic command tests | `python tests/test_skill_executors.py SkillExecutorCommandTests` | MUST | ✅ |
| F2 | Pipeline dispatch and compatibility integration | `python -m unittest discover -s tests -p 'test_*.py' -v` | MUST | ✅ |
| F3 | Project-local executable skill catalog and planner contract | `python tests/test_skill_catalog.py` | MUST | ✅ |
| F4 | Headless MuJoCo physical-effect validation | `python tests/test_skill_executors.py MujocoSkillEffectTests` | SHOULD | ✅ |

## Run record

- F0: schema suite passed (6 tests after target-selector and state-ordering checks were added).
- F1: deterministic command suite passed (8 tests, including disabled-floor and held-state behavior).
- F2: complete repository suite passed (52 tests); six-action dispatch emitted all six actions and updated commanded target state.
- F3: project-local catalog suite passed (3 tests).
- F4: MuJoCo effect suite passed: pick/place displaced the cube to the requested region, push and pull moved it along the requested direction, rotate changed cube yaw, and press compressed the simulated button.
- Static compilation: `python -m compileall -q scripts tests` exited 0.
- Formatting check: `git diff --check` exited 0.
- Git commits were not created because the working tree already contained unrelated user changes and untracked research artifacts.
- Silent-assumption sweep: two same-family rounds were used (`review_independence: same-family`, `acceptance_status: provisional`). The last round reported two semantic gaps and one stale row. They were then addressed by A-016, push/pull clearing validation, and executor-level held-state guards. The sweep budget was exhausted, so these final fixes were verified by the 52-test executor suite but were not independently re-swept.

## Deferred

- Closed-loop force regulation for `press`: the current models provide position control and a button displacement sensor, but no calibrated wrist force sensor.
- Real-robot validation and safety certification.

## Blockers

- None for the requested MuJoCo implementation and validation scope.
