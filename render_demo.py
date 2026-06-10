import os, sys
if not os.environ.get("MUJOCO_GL"):
    if sys.platform == "darwin":
        os.environ["MUJOCO_GL"] = "glfw"
    elif sys.platform.startswith("linux"):
        os.environ["MUJOCO_GL"] = "egl"
    else:
        os.environ["MUJOCO_GL"] = "osmesa"
if os.environ.get("MUJOCO_GL") == "osmesa":
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import numpy as np, mujoco, imageio
from PIL import Image, ImageDraw
from reacher import make_model, run_episode

TARGET = (0.16, 0.07)   # a target that succeeds nominally, fails when degraded

def rollout(mass, latency, noise):
    m = make_model(mass_scale=mass); d = mujoco.MjData(m)
    np.random.seed(2)
    ok, err, frames = run_episode(m, d, TARGET, latency_steps=latency,
                                  sensor_noise=noise, max_steps=240, tol=0.02,
                                  render_frames=True)
    return ok, err, frames

okA, errA, framesA = rollout(1.0, 0, 0.002)      # SIM: tuned conditions
okB, errB, framesB = rollout(5.0, 6, 0.002)      # REAL: 60ms latency, 5x payload
print("sim  success:", okA, "converged err(m):", round(errA, 3))
print("real success:", okB, "converged err(m):", round(errB, 3))

n = min(len(framesA), len(framesB))
def label(fr, title, ok):
    img = Image.fromarray(fr).copy()
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, img.width, 26], fill=(20, 22, 28))
    dr.text((8, 7), title, fill=(235, 235, 235))
    tag = "REACHED" if ok else "MISSED"
    col = (60, 211, 147) if ok else (240, 90, 90)
    dr.text((img.width - 78, 7), tag, fill=col)
    return np.array(img)

combined = []
for k in range(n):
    a = label(framesA[k], "SIM  (as tuned)", okA)
    b = label(framesB[k], "REAL  60ms lag, 5x load", okB)
    gap = np.full((a.shape[0], 6, 3), 30, np.uint8)
    combined.append(np.concatenate([a, gap, b], axis=1))
for _ in range(12):
    combined.append(combined[-1])   # hold last frame

out = os.path.join(os.path.dirname(__file__) or ".", "sim_vs_real.gif")
imageio.mimsave(out, combined, fps=18, loop=0)
print("saved", out, combined[0].shape, "frames:", len(combined))
