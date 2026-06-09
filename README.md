# Sim-to-Real Evaluation MVP

A tiny, runnable version of the product idea: take a robot policy "tuned in
simulation" and map the real-world conditions where it silently fails — *before*
it touches hardware. Built on MuJoCo (the industry-standard physics engine).

## What's here
- `reacher.py`     — a 2-link arm + a Jacobian-transpose task-space PD controller
                     (a real manipulation control scheme). The "policy under test."
- `eval.py`        — the eval harness. Sweeps payload mass x control latency and
                     reports success rate per cell -> `robustness_map.png`.
- `render_demo.py` — renders one rollout in nominal vs degraded conditions side by
                     side -> `sim_vs_real.gif`.

## Run it
```bash
pip install mujoco imageio matplotlib numpy
# headless rendering needs OSMesa:  apt-get install -y libosmesa6
python3 reacher.py        # sanity: nominal reach succeeds
python3 eval.py           # builds the robustness heatmap
python3 render_demo.py    # builds the sim-vs-real gif
```

## The three "sim-to-real gap" knobs (in run_episode)
- `latency_steps`  : control/comms delay. The killer here — a policy tuned at 0ms
                     destabilizes past ~40-60ms.
- `mass_scale`     : payload heavier than spec. Shrinks the safe latency budget.
- `sensor_noise`   : perception noise (m) on the observed end-effector position.

## Why this is the product in miniature
The heatmap IS the deliverable a customer pays for: a verified operating envelope.
Swap the controller for the customer's real policy, swap the reacher for their
robot's MJCF, expand the randomization axes, and add real-hardware spot-checks to
calibrate the sim — that's the path from this toy to a real evaluation service.
