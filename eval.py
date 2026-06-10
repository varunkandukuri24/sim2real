"""
EVALUATION-AS-A-SERVICE, in miniature.

The controller was tuned in sim at NOMINAL dynamics (light payload, zero latency).
A customer wants to know the real-world operating envelope:

    "How much control latency and how heavy a payload can this policy tolerate
     before it silently fails?"

Output: a success-rate heatmap over (latency x payload mass), nominal point marked.
Bright = verified safe.  Dark = failure zone the customer must know before deploying.
"""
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
import numpy as np
import mujoco
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reacher import make_model, run_episode, random_targets

EPISODES_PER_CELL = 14
LATENCY = [0, 1, 2, 3, 4, 6, 8]                 # sim steps @10ms -> 0..80 ms
MASS    = [1.0, 2.0, 3.5, 5.0, 7.0]             # payload multiplier vs spec
SENSOR_NOISE = 0.002                            # 2 mm perception noise (realistic)

def cell_success(model, data, latency, targets):
    wins = 0
    for tx in targets:
        ok, _, _ = run_episode(model, data, tx, latency_steps=latency,
                               sensor_noise=SENSOR_NOISE, max_steps=240, tol=0.02)
        wins += ok
    return wins / len(targets)

def main():
    targets = random_targets(EPISODES_PER_CELL, seed=7)
    grid = np.zeros((len(MASS), len(LATENCY)))
    for i, ms in enumerate(MASS):
        model = make_model(mass_scale=ms)
        data = mujoco.MjData(model)
        np.random.seed(1)
        for j, lat in enumerate(LATENCY):
            grid[i, j] = cell_success(model, data, lat, targets)
        print(f"mass={ms:>4}x  " + " ".join(f"{v:0.2f}" for v in grid[i]))

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=150)
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(LATENCY))); ax.set_xticklabels([f"{l*10}" for l in LATENCY])
    ax.set_yticks(range(len(MASS)));    ax.set_yticklabels([f"{m:g}x" for m in MASS])
    ax.set_xlabel("Control latency  (milliseconds)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Payload mass  (x spec)", fontsize=11, fontweight="bold")
    ax.set_title("Policy robustness map  -  reach-task success rate\n"
                 "verified operating envelope of a sim-tuned controller",
                 fontsize=12.5, fontweight="bold", pad=12)
    for i in range(len(MASS)):
        for j in range(len(LATENCY)):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center",
                    color="white" if v < 0.55 else "black", fontsize=9)
    ax.scatter([0], [0], s=300, facecolors="none", edgecolors="#36d399", linewidths=2.8)
    ax.text(0.18, 0.30, "tuned here", color="#36d399", fontsize=9.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("success rate")
    fig.tight_layout()
    out_dir = os.path.dirname(__file__) or "."
    fig.savefig(os.path.join(out_dir, "robustness_map.png"), bbox_inches="tight")
    np.save(os.path.join(out_dir, "grid.npy"), grid)
    print("\nsaved robustness_map.png")

if __name__ == "__main__":
    main()
