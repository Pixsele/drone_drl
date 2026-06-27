import time

import cv2

import sim.cosysairsim as airsim
import numpy as np

from gymnasium import spaces

from data_transfer.udp_sock import UEDataReceiverUDP, UEDataSenderUDP
from drone_learning.logging_config import setup_logger
from sim.reinforcement_learning.airgym.envs.airsim_env import AirSimEnv


class DroneBaseEnv(AirSimEnv):
    def __init__(self,
                 ip_address,
                 image_shape,
                 params,
                 run_name,
                 camera_name = 0,
                 eval=False,
                 log_image=True,
                 show_image=False,
                 log_info=True
                 ):
        super().__init__(image_shape)


        # Logs
        if log_info:
            self.logger = setup_logger(run_name=run_name)
        self.log_image = log_image
        self.show_image = show_image
        self.log_info = log_info


        # Client Params
        self.client = airsim.MultirotorClient(ip=ip_address)
        self.step_count = 0
        self.reset_count = 0
        self.image_shape = image_shape
        self.camera_name= camera_name
        self.params = params
        self.run_name = run_name
        self.eval = eval
        self.drone_name = "SimpleFlight"


        # Init Positon
        self.spawn_pose = airsim.Vector3r(0.0,0.0,-2.0)
        self.start_pos = self.spawn_pose
        self.state = {
            "position": np.zeros(3),
            "collision": False,
            "prev_position": np.zeros(3),
        }


        # Image Init
        self.image = None
        if self.image_shape[2] == 1:
            self.image_request = airsim.ImageRequest(
                self.camera_name, airsim.ImageType.DepthPerspective, True, False
            )

        if self.image_shape[2] == 3:
            self.image_request = airsim.ImageRequest(
                self.camera_name, airsim.ImageType.Scene, False, False
            )


        # Init Spaces
        self.action_space = self._build_action_space()
        self.observation_space = self._build_obs_space()


        self._setup_flight()

    def __del__(self):
        self.client.reset()

    def _build_action_space(self):
        space = None
        return space

    def _build_obs_space(self):
        space = None
        return space

    def _setup_flight(self):
        self.client.enableApiControl(True, self.drone_name)
        self.client.armDisarm(True, self.drone_name)
        self.client.takeoffAsync(vehicle_name=self.drone_name).join()
        self.client.simSetVehiclePose(
            airsim.Pose(self.spawn_pose, airsim.Quaternionr()),
            ignore_collision=True,
            vehicle_name=self.drone_name
        )
        self.client.hoverAsync(vehicle_name=self.drone_name).join()

    def _get_image(self, responses):
        response = responses[0]
        h, w, c = self.image_shape
        if self.image_shape[2] == 1:
            img1d = np.array(response.image_data_float, dtype=np.float32)

            img1d = 255 / np.maximum(np.ones(img1d.size), img1d)
            img2d = np.reshape(img1d, (response.height, response.width))

            from PIL import Image
            image = Image.fromarray(img2d)
            image = image.resize((w, h)).convert("L")

            img = np.array(image, dtype=np.uint8)
            return img.reshape(h, w, 1)

        if self.image_shape[2] == 3:
            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)

            img_rgb = img1d.reshape(response.height, response.width, 3)

            from PIL import Image
            image = Image.fromarray(img_rgb)
            image = image.resize((w, h))

            img = np.array(image, dtype=np.uint8)
            return img.reshape(h, w, 3)
        return None

    def _get_extra_obs(self):
        return {None}

    def _update_state(self):
        self.drone_state = self.client.getMultirotorState(vehicle_name=self.drone_name)
        collision = self.client.simGetCollisionInfo(vehicle_name=self.drone_name).has_collided
        self.state["prev_position"] = self.state["position"]
        self.state["position"] = self.drone_state.kinematics_estimated.position
        self.state["velocity"] = self.drone_state.kinematics_estimated.linear_velocity
        self.state["collision"] = collision

    def _debug_image(self):
        if self.log_image and self.run_name is not None and self.step_count % 1000 == 0:
            cv2.imwrite(f"./models/{self.run_name}/images/{self.step_count}.jpg", self.image)
            if self.log_info:
                self.logger.debug(f"Image saved to ./models/{self.run_name}/images/{self.step_count}.jpg")

        if self.show_image:
            cv2.imshow(f"image", self.image)
            cv2.waitKey(1)

    def _get_obs(self):
        responses = self.client.simGetImages([self.image_request], vehicle_name=self.drone_name)
        self.image = self._get_image(responses)
        self._debug_image()
        self._update_state()
        extra = self._get_extra_obs()
        return {"image": self.image, **extra}

    def _do_action(self, action):
        vx = float(action[0]) * self.params["vx"]
        vy = float(action[1]) * self.params["vy"]
        vz = float(action[2]) * self.params["vz"]

        self.client.moveByVelocityAsync(
            vx,
            vy,
            vz,
            0.2,
        ).join()

    def _compute_reward(self):
        reward, done, info = None, None, None
        return reward, done, info

    def step(self, action):
        obs, reward, terminated, truncated, info = None, None, None, None, None
        return obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.client.reset()
        self._setup_flight()

        self.reset_count += 1
        self.step_count = 0

        obs = self._get_obs()

        self._custom_reset()
        return obs, {}

    def _custom_reset(self):
        pass
