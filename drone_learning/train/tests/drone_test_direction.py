from datetime import datetime

from drone_learning.logging_config import setup_logger
from drone_learning.train.tests.drone_test_base import DroneTestBase
from drone_learning.wrappers.augmentation_obs import RgbToDepthWrapper
from envs import *


mlflow_params = {
    "experiment_name": "DIRECTION_VALID",
    "run_name": "after_fn",            # before_ft / after_ft
    "tags": {
        "phase": "after",              # before / after
        "state": "valid",
    },
    # "note": "Тест тюненной модели v2 с столбами и тд",    #
    "note": "Тест базовой модели с столбами и тд",

}

test_params = {
    "checkpoint_path": r"C:\Prog\drone_drl\drone_learning\train\models\Direction_Position_Phaze_2_05_07_2026__20-13-03\best_model.zip",
    # "checkpoint_path": r"C:\Prog\drone_drl\drone_learning\train\models\fn_2_21_10_2026__12-32-58\best_model.zip",
    "ue_scenario": "direction_room_5",           # какой сценарий сейчас загружен в UE
    "image_shape": (128, 128, 1),       # как при обучении
    "seeds": list(range(10)),           # одинаковые для before и after
    "deterministic": True,
    "log_info": False,                  # построчный лог env в консоль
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


SCENARIOS = [
    # контроль (внутри обучения)
    {"name": "id_dir0",       "direction_deg": 0,   "target_altitude": 5.0},
    {"name": "id_dir45",      "direction_deg": 45,  "target_altitude": 4.0},

    # края по направлению (обучение ±90°)
    {"name": "dir_85",        "direction_deg": 85,  "target_altitude": 5.0},
    {"name": "dir_-85",       "direction_deg": -85, "target_altitude": 5.0},

    # края по высоте (обучение 1.5–7.0)
    {"name": "alt_1.5",       "direction_deg": 0,   "target_altitude": 1.5},
    {"name": "alt_7.0",       "direction_deg": 0,   "target_altitude": 7.0},
    {"name": "alt_1.0",       "direction_deg": 0,   "target_altitude": 1.0},   # ниже диапазона

    # старт далеко от целевой высоты (обучение ±0.5 м)
    {"name": "start_low",     "direction_deg": 0,   "target_altitude": 5.0, "spawn_z_offset": -3.0,
     "params": {"max_steps": 260}},
    {"name": "start_high",    "direction_deg": 0,   "target_altitude": 3.0, "spawn_z_offset": 3.0,
     "params": {"max_steps": 260}},

    # длинная дистанция
    {"name": "long_x2",       "direction_deg": 30,  "target_altitude": 5.0,
     "params": {"target_distance": 200, "max_steps": 450}},

    # ветер (NED: x — вперёд при dir 0, y — вправо)
    {"name": "crosswind",     "direction_deg": 0,   "target_altitude": 5.0, "wind": (0, 3, 0),
     "params": {"max_steps": 300}},
    {"name": "headwind",      "direction_deg": 0,   "target_altitude": 5.0, "wind": (-2, 0, 0),
     "params": {"max_steps": 300}},

    # другая точка старта (подставь координаты свободного места на своей карте)
    {"name": "other_spot",    "direction_deg": 0,   "target_altitude": 5.0, "spawn_xy": (50, -30)},
]

wrappers = [
    (RgbToDepthWrapper, {}),
]

LOG = False

if __name__ == "__main__":
    run_name = (
        f"{mlflow_params['run_name']}_{test_params['ue_scenario']}_"
        f"{datetime.now().strftime('%d_%m_%Y__%H-%M-%S')}"
    )

    logger = setup_logger(run_name)

    tester = DroneTestBase(
        run_name=run_name,
        mlflow_params=mlflow_params,
        test_params=test_params,
        drone_params=drone_params,
        wrappers=wrappers,
        log=LOG,
    )

    tester.make_env("drone-env-direction")
    tester.load_model(test_params["checkpoint_path"])
    tester.run(SCENARIOS)