"""scripts/deploy.py + a full flight record for offline analysis (same control loop, nothing else changed).

Usage (from the repo root):  python lab1216/deploy_log.py --config level3.toml

Writes lab1216/logs/<stamp>_flight.npz + <stamp>_flight.json:
  - track: measured (Vicon) gate / obstacle poses, the noisy nominal track given to the controller, the seed
    (generated here, so it is always known), drone start position
  - every control step: full observation, action, loop timing, terminated / truncated
  - result: track time, gates passed, finished, how it ended (normal / Ctrl+C / error)
  - versions: git branch + commit + dirty files, md5 of race_ppo.npz, the whole config, env variables RL_*
  - flight number of the day, wall-clock time, a short note typed after landing (battery change, crash, ...)
The controller's own log (d_hat, raw policy action, safety-filter correction) goes to
lab1216/logs/<stamp>_ctrl_*.npz via RL_LOG.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import fire
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGDIR = ROOT / "lab1216" / "logs"
logger = logging.getLogger("deploy_log")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"? {e}"


def _arr(x):
    try:
        return np.asarray(x).copy()
    except Exception:  # noqa: BLE001
        return None


def _track(env) -> dict:
    """Measured and nominal track as the environment holds it (fields that do not exist are skipped)."""
    u, out = env.unwrapped, {}
    for grp in ("gates", "obstacles", "drones"):
        g = getattr(u, grp, None)
        for f in ("pos", "quat", "nominal_pos", "nominal_quat"):
            v = _arr(getattr(g, f, None)) if g is not None else None
            if v is not None and v.dtype != object:
                out[f"{grp}_{f}"] = v
    return out


def main(config: str = "level3.toml", controller: str | None = None, render: bool = False):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    os.environ.setdefault("RL_LOG", str(LOGDIR / f"{stamp}_ctrl"))  # controller log, read when it is imported
    n_today = len(list(LOGDIR.glob("*_flight.json"))) + 1
    seed = int(np.random.default_rng().integers(1, 2**31 - 1))

    import gymnasium
    import rclpy

    from lsy_drone_racing.envs.race_core import RaceCoreEnv
    from lsy_drone_racing.utils import load_config, load_controller
    from lsy_drone_racing.utils.deploy_viewer import DeployViewer

    cfg_path = ROOT / "config" / config
    rec = dict(stamp=stamp, flight_no_today=n_today, config_file=config, config_text=cfg_path.read_text(),
               git_branch=_git("branch", "--show-current"), git_commit=_git("rev-parse", "HEAD"),
               git_dirty=_git("status", "--short"), env_rl={k: v for k, v in os.environ.items() if k.startswith("RL_")},
               seed=seed, host=os.uname().nodename, python=sys.executable)
    rclpy.init()
    cfg = load_config(cfg_path)
    if controller is not None:
        cfg.controller.file = controller
    npz = ROOT / "lsy_drone_racing/control" / Path(cfg.controller.file).with_suffix(".npz").name
    pol = Path(os.environ.get("RL_POLICY", npz))
    rec["controller_file"] = cfg.controller.file
    rec["policy_file"] = str(pol)
    rec["policy_md5"] = hashlib.md5(pol.read_bytes()).hexdigest() if pol.exists() else "missing"
    cfg_seed = int(cfg.env.seed)
    if cfg_seed not in (-1, 0):
        seed = rec["seed"] = cfg_seed  # a fixed seed in the config (e.g. final.toml) is used as given
    print(f"\n==== flight {n_today} today | {stamp} | branch {rec['git_branch']} | policy md5 {rec['policy_md5'][:8]}"
          f" | seed {seed}\n")

    steps, end, track0, track1, ep_time, finished, n_passed = [], "error", {}, {}, None, False, None
    env = viewer = None
    try:
        env = gymnasium.make("RealDroneRacing-v0", drones=cfg.deploy.drones, freq=cfg.env.freq, track=cfg.env.track,
                             randomizations=cfg.env.randomizations, dynamics=cfg.sim.dynamics,
                             sensor_range=cfg.env.sensor_range, control_mode=cfg.env.control_mode)
        if render:
            vcfg = cfg.sim.copy_and_resolve_references()
            vcfg.drone = cfg.deploy.drones[0]["drone"]
            vcfg.camera = -1
            venv = RaceCoreEnv(n_envs=1, n_drones=1, freq=cfg.env.freq, sim_config=vcfg,
                               sensor_range=cfg.env.sensor_range, track=cfg.env.track,
                               control_mode=cfg.env.control_mode, seed=seed, device="cpu")
            viewer = DeployViewer(venv)
            viewer.warm_up()
        obs, info = env.reset(seed=seed, options=cfg.deploy)
        track0 = _track(env)
        next_obs = obs
        if render:
            viewer.set_track(gates_pos=env.unwrapped.gates.pos, gates_quat=env.unwrapped.gates.quat,
                             obstacles_pos=env.unwrapped.obstacles.pos)
            viewer.update(obs["pos"], obs["quat"])
        ctrl = load_controller(ROOT / "lsy_drone_racing/control" / cfg.controller.file)(obs, info, cfg)
        start = time.perf_counter()
        end = "loop"
        while rclpy.ok():
            t_loop = time.perf_counter()
            obs, info = env.unwrapped.obs(), env.unwrapped.info()
            obs = {k: v[0] for k, v in obs.items()}
            action = ctrl.compute_control(obs, info)
            t_ctrl = time.perf_counter()
            next_obs, reward, terminated, truncated, info = env.step(action)
            if render:
                viewer.update(next_obs["pos"], next_obs["quat"])
            done = ctrl.step_callback(action, next_obs, reward, terminated, truncated, info)
            steps.append(dict(t=t_loop - start, ctrl_ms=(t_ctrl - t_loop) * 1e3, action=np.asarray(action),
                              terminated=bool(np.any(terminated)), truncated=bool(np.any(truncated)),
                              **{f"obs_{k}": np.asarray(v) for k, v in obs.items()}))
            if terminated or truncated or done:
                end = "terminated" if np.any(terminated) else "truncated" if np.any(truncated) else "controller_done"
                break
            if (dt := (time.perf_counter() - t_loop)) < (1 / cfg.env.freq):
                time.sleep(1 / cfg.env.freq - dt)
            else:
                logger.warning(f"Controller execution time exceeded loop frequency by {dt - 1 / cfg.env.freq:.3f}s.")
        ep_time = time.perf_counter() - start
        n_passed = int(np.ravel(next_obs["n_gates_passed"])[0])
        finished = bool(n_passed == next_obs["gate_sequence"].shape[0])
        print(f"Track time: {ep_time:.3f}s" if finished else "Task not completed")
        if hasattr(ctrl, "episode_callback"):
            ctrl.episode_callback()  # writes the controller log
    except KeyboardInterrupt:
        end = "ctrl_c"
        raise
    except Exception:  # noqa: BLE001
        rec["error"] = traceback.format_exc()
        raise
    finally:
        try:
            if env is not None:
                track1 = _track(env)
        except Exception:  # noqa: BLE001
            pass
        if env is not None:
            env.close()
        if viewer is not None:
            viewer.close()
        rec.update(end=end, track_time=ep_time, finished=finished, n_gates_passed=n_passed, n_steps=len(steps),
                   wall_end=datetime.datetime.now().isoformat(timespec="seconds"))
        _save(stamp, rec, track0, track1, steps)


def _save(stamp, rec, track0, track1, steps):
    data = {f"track_{k}": v for k, v in track0.items()}
    data.update({f"trackend_{k}": v for k, v in track1.items()})
    if steps:
        for k in steps[0]:
            try:
                data[f"step_{k}"] = np.stack([np.asarray(s[k]) for s in steps])
            except Exception:  # noqa: BLE001
                pass
    data["meta_json"] = np.array(json.dumps(rec, default=str))
    np.savez(LOGDIR / f"{stamp}_flight.npz", **data)
    (LOGDIR / f"{stamp}_flight.json").write_text(json.dumps(rec, indent=1, default=str, ensure_ascii=False))
    t = f"{rec['track_time']:.3f} s" if rec["finished"] else f"not completed ({rec['end']})"
    print(f"\n==== saved lab1216/logs/{stamp}_flight.npz | flight {rec['flight_no_today']} | {t}")
    try:
        note = input("备注（换过电池 / 撞门 / 擦门等，没有就直接按回车）: ").strip()
    except Exception:  # noqa: BLE001
        note = ""
    rec["note"] = note
    (LOGDIR / f"{stamp}_flight.json").write_text(json.dumps(rec, indent=1, default=str, ensure_ascii=False))
    with open(LOGDIR / "flights.txt", "a") as f:
        f.write(f"{rec['flight_no_today']:3d}  {stamp}  {rec['git_branch']}  md5 {rec['policy_md5'][:8]}  seed {rec['seed']}"
                f"  {t}  {note}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("jax").setLevel(logging.ERROR)
    logging.getLogger("lsy_drone_racing").setLevel(logging.INFO)
    logger.setLevel(logging.INFO)
    fire.Fire(main)
