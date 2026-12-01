from datetime import datetime

from drone_learning.logging_config import setup_logger
from drone_learning.train.drone_train_base import DroneTrainBase
from drone_learning.wrappers.augmentation_obs import RgbToDepthWrapper
from drone_learning.extractors.direction_extractor import DirectionPositionExtractor
from envs import *

mlflow_params = {
    "experiment_name": "DIRECTION_VALID",
    "run_name": "fn_2",
    "tags": {
        "phase": "after",
        "state": "traint",
    },
    "note": "Тюнинг базовой модели на эксперементальных сценах вторая итерация c room5",
}


ppo_params = {
    "checkpoint_path": r"C:\Prog\drone_drl\drone_learning\train\models\Direction_Position_Phaze_2_05_07_2026__20-13-03\best_model.zip",
    "total_timesteps": 50_000,  # кол-во шагов
    "step_length": 0.25,  # длина шага агента
    "learning_rate": 3e-4,  # скорость обучения
    "batch_size": 256,  # размер батча
    "n_steps": 2048,  # шагов на обновление
    "n_epochs": 10,  # эпох на обновление
    "gamma": 0.99,  # коэф. дисконтирования
    "gae_lambda": 0.95,  # lambda
    "clip_range": 0.2,  # клиппинг PPO
    "ent_coef": 0.01,  # коэф. энтропии
    "vf_coef": 0.5,  # коэф. функции ценности
    "max_grad_norm": 0.5,  # макс. норма градиента
    "image_shape": (128, 128, 3),  # размер входного изображения
}

drone_params = {
    "direction": [1.0, 0.0, 0.0],
    "camera_name": 0,

    "progress_reward": 1.0,
    "target_reward": 10.0,
    "lateral_penalty": 0.8,
    "altitude_penalty": 0.25,
    "collision_fine": 6.0,

    # --- действия / лимиты ---
    "vx": 2.5,
    "vy": 2.5,
    "vz": 1.0,
    "max_steps": 200,

    "target_altitude": 5.0,
    "target_distance": 100.0,

    "angle_warmup_steps": 200,
    "altitude_warmup_steps": 100,

    "target_altitude_min": 1.5,
    "target_altitude_max": 7.0,
    "max_altitude": 7.0,
}

wrappers = [
    (RgbToDepthWrapper, {}),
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
        "drone-env-direction"
    )

    trainer.load_model(
         checkpoint_path=ppo_params["checkpoint_path"],
         lr=ppo_params["learning_rate"],
         clip_range=ppo_params["clip_range"],
    )
    '''
    trainer.make_model(
        DirectionPositionExtractor,
        {
            "cnn_output_dim": 512,
            "proprio_output_dim": 32,
        }
    )
    '''

    trainer.train()