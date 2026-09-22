from datetime import datetime

from drone_learning.extractors.qr_extractor import QRExtractor
from drone_learning.logging_config import setup_logger
from drone_learning.train.drone_train_base import DroneTrainBase
from envs.drone_qr_env import DroneDirectionQREnv

mlflow_params = {
    "experiment_name": "QR_LAND",
    "run_name": "Object_Random",
    "tags": {
        "curriculum_stage": "phaze_5",
    },
    "note": "Train with object random: puddle, tree",
}

ppo_params = {
    "checkpoint_path": r"C:\Prog\drone_drl\drone_learning\train\models\Phaze_4_QR_Land_Without_Wx_29_06_2026__17-54-30\best_model.zip",
    "total_timesteps": 100_000,         # кол-во шагов
    "step_length": 0.25,                # длина шага агента
    "learning_rate": 2e-4,              # скорость обучения
    "batch_size": 256,                  # размер батча
    "n_steps": 2048,                    # шагов на обновление
    "n_epochs": 10,                     # эпох на обновление
    "gamma": 0.99,                      # коэф. дисконтирования
    "gae_lambda": 0.95,                 # lambda
    "clip_range": 0.2,                  # клиппинг PPO
    "ent_coef": 0.01,                   # коэф. энтропии
    "vf_coef": 0.5,                     # коэф. функции ценности
    "max_grad_norm": 0.5,               # макс. норма градиента
    "image_shape": (256, 256, 3),       # размер входного изображения
}

drone_params = {
    "yolo_model": r"C:\Prog\drone_drl\yolo_models\super_1280_color.pt",

    # --- камера ---
    "camera_name": "bottom_center",
    "camera_fov": 90,
    "img_width": 256,
    "marker_size_m": 1.0,
    "min_marker_px": 32,
    "fov_drift_margin": 0.7,

    "time_penalty": 0.05,
    "vis_hold": 3,

    "descent_xy_threshold": 2.0,
    "descent_reward": 8.0,

    # --- награда снижения ---
    "progress_reward": 5.0,    # главный драйвер: уменьшение высоты
    "stab_penalty": 0.5,       # штраф за крен^2 + тангаж^2

    "dist_penalty": 0.05,

    "visible_reward": 0.1,
    "invisible_penalty": 0.2,

    # --- мягкая посадка ---
    "soft_zone": 1.5,          # ниже этой высоты штрафуем |vz|
    "soft_penalty": 1.0,       # вес штрафа за вертикальную скорость у земли
    "soft_vz_threshold": 1.0,  # |vz| ниже этого = посадка засчитана мягкой

    # --- терминальные ---
    "land_z": 0.0,
    "land_threshold": 1.0,     # высота, при которой касание = посадка
    "land_reward": 100.0,      # награда за мягкую посадку
    "collision_fine": 30.0,    # штраф за жёсткое касание
    "collision_scale": 3.0,

    # --- старт эпизода ---
    "spawn_z_min": 7.0,
    "spawn_z_max": 20.0,
    # "spawn_xy_drift": 2.0,

    # --- действия / лимиты ---
    "vx": 1.5,
    "vy": 1.5,
    "vz": 1.5,
    "max_steps": 200,

    "qr_move_after_episodes": 1_000,
}

wrappers = [
    # (RgbToDepthWrapper, {}),
]

LOG = True

if __name__ == "__main__":
    run_name = f"{mlflow_params["run_name"]}_{datetime.now().strftime('%d_%m_%Y__%H-%M-%S')}"

    logger = setup_logger(run_name)

    if not LOG:
        logger.error("Models is not LOGGING")

    trainer = DroneTrainBase(
        run_name=run_name,
        mlflow_params=mlflow_params,
        ppo_params=ppo_params,
        drone_params=drone_params,
        wrappers=wrappers,
        log=LOG,
    )

    trainer.init_logger()

    trainer.make_vec_env(
        "drone-env-qr"
    )

    trainer.load_model(
        checkpoint_path=ppo_params["checkpoint_path"],
        lr=ppo_params["learning_rate"],
        clip_range=ppo_params["clip_range"],
    )

    # trainer.make_model(
    #     QRExtractor,
    #     {
    #         "cnn_output_dim": 512,
    #         "direction_output_dim": 64,
    #         "proprio_output_dim": 32,
    #     }
    # )

    trainer.train()