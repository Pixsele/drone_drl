from datetime import datetime

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecTransposeImage, VecNormalize, DummyVecEnv
from envs.drone_qr_env import DroneDirectionQREnv

drone_params = {
    "yolo_model": r"C:\Prog\drone_drl\yolo_models\super_1280_color.pt",

    "camera_name": "bottom_center",

    "time_penalty": 0.05,
    "vis_hold": 3,

    "descent_xy_threshold": 2.0,
    "descent_reward": 8.0,

    "progress_reward": 5.0,
    "stab_penalty": 0.5,
    "dist_penalty": 0.05,

    "visible_reward": 0.1,
    "invisible_penalty": 0.2,

    "soft_zone": 1.5,
    "soft_penalty": 1.0,
    "soft_vz_threshold": 1.0,

    "land_z": 0.0,
    "land_threshold": 1.0,
    "land_reward": 100.0,
    "collision_fine": 30.0,
    "collision_scale": 3.0,

    "spawn_z_min": 12.0,
    "spawn_z_max": 15.0,
    "spawn_xy_drift": 4.0,

    "vx": 1.5,
    "vy": 1.5,
    "vz": 1.0,
    "max_steps": 200,

    "qr_move_after_episodes": 1_000,
}

IMAGE_SHAPE = (256, 256, 3)
CHECKPOINT  = r"C:\Prog\drone_drl\drone_learning\train\models\Phaze_2_QR_Land_16_06_2026__17-55-38\best_model.zip"
N_EPISODES  = 10
SHOW_DEBUG  = True


def make_env():
    env = gym.make(
        "drone-env-qr",
        ip_address="127.0.0.1",
        image_shape=IMAGE_SHAPE,
        params=drone_params,
        run_name="test_run",
        eval=True,
        camera_name=drone_params["camera_name"],
        show_debug=SHOW_DEBUG,
        log_info=False,
    )
    return env


if __name__ == "__main__":
    env = VecTransposeImage(DummyVecEnv([make_env]))

    model = PPO.load(CHECKPOINT, env=env, device="cuda")
    print(f"Модель загружена: {CHECKPOINT}")

    successes = 0
    collisions = 0

    for ep in range(N_EPISODES):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        step = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += float(reward[0])
            step += 1

        info = info[0]
        success = info.get("success", False)
        collision = info.get("collision", False)
        final_dist = info.get("ep/final_dist", float("nan"))
        min_dist = info.get("ep/min_dist", float("nan"))
        vis_frac = info.get("ep/vis_frac", float("nan"))
        touchdown_vz = info.get("ep/touchdown_vz", float("nan"))

        if success:
            successes += 1
        if collision:
            collisions += 1

        print(
            f"ep={ep+1:2d} | "
            f"steps={step:3d} | "
            f"reward={ep_reward:+.1f} | "
            f"success={success} | "
            f"collision={collision} | "
            f"final_dist={final_dist:.2f} | "
            f"min_dist={min_dist:.2f} | "
            f"vis={vis_frac:.2f} | "
            f"vz={touchdown_vz:.3f}"
        )

    print("=" * 60)
    print(f"Итого: success={successes}/{N_EPISODES}  collision={collisions}/{N_EPISODES}")
    print("=" * 60)

    env.close()