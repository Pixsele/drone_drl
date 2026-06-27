import time

import cv2

import sim.cosysairsim as airsim
import numpy as np

from gymnasium import spaces

from data_transfer.udp_sock import UEDataReceiverUDP, UEDataSenderUDP
from envs.drone_base_env import DroneBaseEnv

class DroneDirectionEnv(DroneBaseEnv):
    def __init__(self, ip_address, image_shape, params, run_name, camera_name = 0 ,eval=False, log_image=True, show_image=False, log_info=True):
        super().__init__(
            ip_address,
            image_shape,
            params,
            run_name,
            camera_name,
            eval,
            log_image,
            show_image,
            log_info,
        )

        self.clientSock = UEDataReceiverUDP()
        self.serverSock = UEDataSenderUDP()
        self.serverSock.send_bool(True)
        time.sleep(0.5)

    def __del__(self):
        self.client.reset()

    def _build_action_space(self):
        space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )
        return space

    def _build_obs_space(self):
        space =  spaces.Dict({
            "image": spaces.Box(
                low=0,
                high=255,
                shape=self.image_shape,
                dtype=np.uint8
            ),
            "direction": spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(3,),
                dtype=np.float32
            ),
        })
        return space

    def _get_extra_obs(self):
        direction = np.array(self.params["direction"], dtype=np.float32)
        return {"direction": direction}

    def _compute_reward(self):
        direction = np.array(self.params["direction"], dtype=np.float32)
        direction = direction / np.linalg.norm(direction)

        pos = np.array([self.state["position"].x_val,
                        self.state["position"].y_val,
                        self.state["position"].z_val])

        last_pos = np.array([self.state["prev_position"].x_val,
                             self.state["prev_position"].y_val,
                             self.state["prev_position"].z_val])

        reward = 0.0

        displacement = pos - last_pos
        progress = np.dot(displacement, direction)
        r_progress = self.params["progress_reward"] * progress

        lateral = displacement - np.dot(displacement, direction) * direction
        lateral_dist = np.linalg.norm(lateral)
        r_lateral = -self.params["lateral_penalty"] * lateral_dist

        reward += r_progress + r_lateral

        done = False
        info = {}
        r_collision = 0.0

        if self.state["collision"]:
            r_collision = -self.params["collision_fine"]
            if pos[2] < abs(0.2):
                r_collision =-self.params["collision_fine"]*2
            reward += r_collision
            done = True
            info = {"success": False, "collision": True}

        if self.log_info:
            self.logger.info(
                f"drone={self.drone_name} | "
                f"eval={self.eval} | "
                f"step={self.step_count:3d} | "
                f"progress={r_progress:+.3f} | "
                f"lateral={r_lateral:+.3f} | "
                # f"altitude={r_altitude:+.3f} | "
                f"collision={r_collision:+.3f} | "
                f"total={reward:+.3f} | "
                f"dir={self.params['direction']} | "
                f"pos=[{pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}] | "
                f"done={done} | "
                f"info=[{info}]"
            )

        return reward, done, info

    def step(self, action):
        self._do_action(action)
        obs = self._get_obs()

        reward, done, info = self._compute_reward()

        terminated = done
        truncated = False

        if not terminated:
            direction = np.array(self.params["direction"], dtype=np.float32)
            direction /= (np.linalg.norm(direction) + 1e-6)
            distance_traveled = np.dot(
                np.array([self.state["position"].x_val,
                          self.state["position"].y_val,
                          self.state["position"].z_val]) - self.start_pos,
                direction
            )
            if distance_traveled > self.params["target_distance"]:
                reward += self.params["target_reward"]
                terminated = True
                info["success"] = True
                info["collision"] = False

            if self.step_count >= self.params["max_steps"]:
                truncated = True
                info["success"] = False
                info["collision"] = False

        self.step_count += 1

        return obs, reward, terminated, truncated, info

    def _custom_reset(self):
        r = self.reset_count

        self.serverSock.send_bool(True)

        if not self.eval:
            # if r < 50:
            #     angle = 0.0
            # elif r < 150:
            #     angle = np.random.uniform(-np.pi / 6, np.pi / 6)
            # elif r < 350:
            #     angle = np.random.uniform(-np.pi / 3, np.pi / 3)
            # else:
            angle = np.random.uniform(-np.pi / 2, np.pi / 2)
            self.params["direction"] = [float(np.cos(angle)), float(np.sin(angle)), 0.0]

        if self.log_info:
            self.logger.info(
                f"drone={self.drone_name} | "
                f"eval={self.eval} | "
                f"reset_count={self.reset_count:3d} | "
                 f"direction={self.params.get('direction', 'N/A')} | "
            )

        self.start_pos = np.array([
            self.drone_state.kinematics_estimated.position.x_val,
            self.drone_state.kinematics_estimated.position.y_val,
            self.drone_state.kinematics_estimated.position.z_val,
        ])
