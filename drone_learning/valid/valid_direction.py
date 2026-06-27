import argparse
import numpy as np
import csv
import os
from datetime import datetime
from collections import defaultdict

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage, VecNormalize

from envs.drone_direction_env import DroneDirectionEnv
DEFAULT_PARAMS = {
    "vx": 2.0,
    "vy": 2.0,
    "vz": 0.5,
    "direction": [1.0, 0.0, 0.0],
    "progress_reward": 1.0,
    "lateral_penalty": 0.5,
    "altitude_penalty": 0.3,
    "collision_fine": 10.0,
    "target_distance": 10.0,
    "target_reward": 20.0,
    "max_steps": 200,
}

IMAGE_SHAPE = (128, 128, 1)
IP_ADDRESS  = "127.0.0.1"
CAMERA_NAME = 0

def make_env(params: dict, vecnorm_path: str | None = None):
    def _init():
        env = DroneDirectionEnv(
            ip_address=IP_ADDRESS,
            image_shape=IMAGE_SHAPE,
            params=params,
            run_name=None,
            camera_name=CAMERA_NAME,
            eval=True,
            log_image=False,
            show_image=False,
            log_info=False,
        )
        return env

    venv = DummyVecEnv([_init])
    venv = VecTransposeImage(venv)

    if vecnorm_path and os.path.exists(vecnorm_path):
        venv = VecNormalize.load(vecnorm_path, venv)
        venv.training = False
        venv.norm_reward = False
        print(f"[validate] VecNormalize loaded from {vecnorm_path}")
    else:
        print("[validate] No VecNormalize — running without normalization")

    return venv


def random_directions(n: int, angle_range: float = np.pi / 2) -> list[np.ndarray]:
    angles = np.random.uniform(-angle_range, angle_range, size=n)
    return [np.array([np.cos(a), np.sin(a), 0.0], dtype=np.float32) for a in angles]


def run_validation(
    model_path: str,
    vecnorm_path: str | None,
    n_episodes: int,
    angle_range: float,
    tb_log_dir: str | None,
    csv_path: str | None,
):
    params = DEFAULT_PARAMS.copy()
    directions = random_directions(n_episodes, angle_range)

    params["direction"] = directions[0].tolist()

    env = make_env(params, vecnorm_path)
    model = PPO.load(model_path, env=env)
    print(f"[validate] Model loaded: {model_path}")
    print(f"[validate] Episodes: {n_episodes}  |  angle_range: ±{np.degrees(angle_range):.0f}°\n")

    tb_writer = None
    if tb_log_dir:
        try:
            from torch.utils.tensorboard import SummaryWriter
            run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
            tb_writer = SummaryWriter(log_dir=os.path.join(tb_log_dir, run_tag))
            print(f"[validate] TensorBoard: {tb_log_dir}/{run_tag}")
        except ImportError:
            print("[validate] tensorboard not available — skipping TB logs")

    csv_file = csv_writer = None
    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["episode", "angle_deg", "direction_x", "direction_y",
                              "total_reward", "steps", "success", "collision", "truncated"])

    results = defaultdict(list)

    for ep in range(n_episodes):
        direction = directions[ep]
        angle_deg = float(np.degrees(np.arctan2(direction[1], direction[0])))

        params["direction"] = direction.tolist()

        obs = env.reset()
        done = False
        total_reward = 0.0
        steps = 0
        success = False
        collision = False
        truncated = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_arr, info_arr = env.step(action)

            done = bool(done_arr[0])
            info = info_arr[0]
            total_reward += float(reward[0])
            steps += 1

        success   = bool(info.get("success", False))
        collision = bool(info.get("collision", False))
        truncated = (not success and not collision)

        results["reward"].append(total_reward)
        results["steps"].append(steps)
        results["success"].append(int(success))
        results["collision"].append(int(collision))
        results["truncated"].append(int(truncated))

        if tb_writer:
            tb_writer.add_scalar("val/reward",    total_reward, ep)
            tb_writer.add_scalar("val/steps",     steps,        ep)
            tb_writer.add_scalar("val/success",   int(success), ep)
            tb_writer.add_scalar("val/collision", int(collision), ep)
            tb_writer.add_scalar("val/angle_deg", angle_deg,    ep)

        if csv_writer:
            csv_writer.writerow([
                ep, f"{angle_deg:.1f}",
                f"{direction[0]:.4f}", f"{direction[1]:.4f}",
                f"{total_reward:.3f}", steps,
                int(success), int(collision), int(truncated)
            ])

        status = "SUCCESS" if success else ("COLLISION" if collision else "TIMEOUT")
        print(f"  ep {ep+1:3d}/{n_episodes}  angle={angle_deg:+6.1f}°  "
              f"reward={total_reward:+7.2f}  steps={steps:3d}  [{status}]")

    n = len(results["reward"])
    summary = {
        "n_episodes":     n,
        "success_rate":   np.mean(results["success"]),
        "collision_rate": np.mean(results["collision"]),
        "timeout_rate":   np.mean(results["truncated"]),
        "reward_mean":    np.mean(results["reward"]),
        "reward_std":     np.std(results["reward"]),
        "reward_min":     np.min(results["reward"]),
        "reward_max":     np.max(results["reward"]),
        "steps_mean":     np.mean(results["steps"]),
    }

    if tb_writer:
        for k, v in summary.items():
            if k != "n_episodes":
                tb_writer.add_scalar(f"val_summary/{k}", v, 0)
        tb_writer.close()

    if csv_file:
        csv_file.close()

    print("\n" + "═" * 55)
    print(f"  Validation summary  ({n} episodes, ±{np.degrees(angle_range):.0f}°)")
    print("═" * 55)
    print(f"  Success rate   : {summary['success_rate']*100:6.1f}%")
    print(f"  Collision rate : {summary['collision_rate']*100:6.1f}%")
    print(f"  Timeout rate   : {summary['timeout_rate']*100:6.1f}%")
    print(f"  Reward  mean   : {summary['reward_mean']:+.2f}  ±{summary['reward_std']:.2f}")
    print(f"  Reward  range  : [{summary['reward_min']:+.2f}, {summary['reward_max']:+.2f}]")
    print(f"  Steps   mean   : {summary['steps_mean']:.1f}")
    print("═" * 55)

    env.close()
    return summary

if __name__ == "__main__":
    model = r"C:\Prog\drone_drl\drone_learning\train\models\Test_PPO_DirectionV3_08_05_2026__19-02-33\best_model.zip"
    vecnorm = None
    n_episodes = 100
    angle_range = 90.0
    tb_log = "./val_logs"
    csv_file = "./val_results.csv"
    seed = 42

    np.random.seed(seed)

    run_validation(
        model,
        vecnorm,
        n_episodes,
        angle_range,
        tb_log,
        csv_file,
    )