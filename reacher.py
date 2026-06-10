"""
A minimal sim-to-real EVALUATION demo built on MuJoCo.

The story this code tells:
  1. We have a 2-link robot arm and a controller that was "tuned in simulation"
     under NOMINAL dynamics (the physics the developer assumed).
  2. The real world differs: heavier payloads, control latency, sensor noise,
     weaker actuators. These are the classic sources of the "sim-to-real gap."
  3. Evaluation-as-a-service = systematically sweep those real-world parameters
     and report WHERE the policy breaks, *before* it ever touches hardware.

The controller here is operational-space PD via the Jacobian transpose:
     tau = J^T * ( Kp*(target - ee_pos) - Kd*ee_vel )
This is a real, widely-used manipulation control scheme -- good to know the name.
"""
import os, sys
if not os.environ.get("MUJOCO_GL"):
    if sys.platform == "darwin":
        os.environ["MUJOCO_GL"] = "glfw"
    elif sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"   # WSL/Linux headless; see README if this fails
    else:
        os.environ["MUJOCO_GL"] = "osmesa"
if os.environ.get("MUJOCO_GL") == "osmesa":
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")

import numpy as np
import mujoco

# ---- The robot: a 2-link planar arm viewed top-down (gravity off in-plane) ----
def make_model(mass_scale=1.0):
    L = 0.12  # link length
    xml = f"""
    <mujoco>
      <option timestep="0.01" gravity="0 0 0" integrator="implicitfast"/>
      <visual><global offwidth="480" offheight="480"/></visual>
      <worldbody>
        <light pos="0 0 1"/>
        <camera name="top" pos="0 0 0.9" xyaxes="1 0 0 0 1 0"/>
        <geom type="plane" size="0.4 0.4 0.05" rgba="0.12 0.13 0.16 1"/>
        <site name="target" pos="0.15 0.05 0.01" size="0.012" rgba="0.95 0.55 0.1 1"/>
        <body name="link1" pos="0 0 0.02">
          <joint name="shoulder" type="hinge" axis="0 0 1" damping="0.05"/>
          <geom type="capsule" fromto="0 0 0 {L} 0 0" size="0.012"
                rgba="0.30 0.62 0.95 1" mass="{0.20*mass_scale}"/>
          <body name="link2" pos="{L} 0 0">
            <joint name="elbow" type="hinge" axis="0 0 1" damping="0.05"/>
            <geom type="capsule" fromto="0 0 0 {L} 0 0" size="0.010"
                  rgba="0.55 0.78 0.98 1" mass="{0.15*mass_scale}"/>
            <site name="ee" pos="{L} 0 0" size="0.012" rgba="0.20 0.95 0.55 1"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor joint="shoulder" gear="1" ctrlrange="-2 2"/>
        <motor joint="elbow"    gear="1" ctrlrange="-2 2"/>
      </actuator>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)


def ee_jacobian(model, data, ee_id):
    """3xN positional Jacobian of the end-effector site (we use x,y rows)."""
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, ee_id)
    return jacp[:2, :]  # planar


def run_episode(model, data, target_xy, *,
                gain_error=1.0, latency_steps=0, sensor_noise=0.0,
                max_steps=240, tol=0.02, render_frames=None):
    """
    Run one reach. Returns (success, settle_steps, frames_or_None).
      gain_error    : actuator strength multiplier (1.0 = as tuned; <1 weak motor)
      latency_steps : control delay in sim steps (10ms each) -- a real comms/compute lag
      sensor_noise  : std-dev (meters) of noise added to the perceived EE position
    These three are the "real-world" knobs the developer never tuned against.
    """
    mujoco.mj_resetData(model, data)
    data.qpos[:] = [0.6, 0.9]   # bent start (avoid the straight-arm singularity)
    ee_id  = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee")
    tgt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target")
    model.site_pos[tgt_id, :2] = target_xy
    mujoco.mj_forward(model, data)

    Kp, Kd = 180.0, 5.0         # gains "tuned in sim" at nominal dynamics
    obs_buffer = []
    true_errs = []
    renderer = None
    frames = []
    if render_frames is not None:
        renderer = mujoco.Renderer(model, 360, 360)

    target = np.array(target_xy)
    for t in range(max_steps):
        ee = data.site_xpos[ee_id][:2].copy()
        obs = ee + np.random.normal(0, sensor_noise, size=2) if sensor_noise > 0 else ee
        # control latency: the controller acts on a DELAYED observation
        obs_buffer.append(obs)
        ee_seen = obs_buffer[max(0, len(obs_buffer) - 1 - latency_steps)]

        J = ee_jacobian(model, data, ee_id)
        ee_vel = J @ data.qvel
        force = Kp * (target - ee_seen) - Kd * ee_vel      # PD in task space
        tau = J.T @ force                                  # map to joint torques
        data.ctrl[:] = np.clip(gain_error * tau, -2, 2)

        mujoco.mj_step(model, data)

        true_errs.append(float(np.linalg.norm(data.site_xpos[ee_id][:2] - target)))
        if renderer is not None and t % 5 == 0:
            renderer.update_scene(data, camera="top")
            frames.append(renderer.render())

    # success = the arm actually CONVERGED near the target (avg over final window),
    # not just briefly passed through it -- robust to instantaneous sensor noise.
    converged_err = float(np.mean(true_errs[-40:]))
    success = converged_err < tol
    if renderer is not None:
        renderer.close()
    return bool(success), converged_err, (frames if render_frames is not None else None)


def random_targets(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        r = rng.uniform(0.08, 0.21)          # reachable annulus
        a = rng.uniform(-2.6, 2.6)
        out.append((r * np.cos(a), r * np.sin(a)))
    return out


if __name__ == "__main__":
    m = make_model()
    d = mujoco.MjData(m)
    # sanity: nominal conditions should succeed
    ok, settle, _ = run_episode(m, d, (0.15, 0.05))
    print("nominal reach success:", ok, "settled at step", settle)
