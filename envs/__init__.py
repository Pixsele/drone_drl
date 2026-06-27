from gymnasium.envs.registration import register
from .drone_base_env import DroneBaseEnv
from .drone_direction_env import DroneDirectionEnv
from .drone_qr_env import DroneDirectionQREnv
from .drone_land_env import DroneLandEnv

register(
    id="drone-env-direction",
    entry_point="envs:DroneDirectionEnv",
)

register(
    id="drone-env-qr",
    entry_point="envs:DroneDirectionQREnv",
)

register(
    id="drone-env-land",
    entry_point="envs:DroneLandEnv",
)