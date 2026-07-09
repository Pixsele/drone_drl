import time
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

    def _setup_flight(self):
        self.client.enableApiControl(True, self.drone_name)
        self.client.armDisarm(True, self.drone_name)

        self.client.simSetVehiclePose(
            airsim.Pose(self.spawn_pose, airsim.Quaternionr()),
            ignore_collision=True,
            vehicle_name=self.drone_name
        )

        self.client.moveByVelocityAsync(0, 0, 0, duration=0.1).join()
        self.client.hoverAsync(vehicle_name=self.drone_name).join()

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
            "position": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(1,),
                dtype=np.float32
            ),
            "target_altitude": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(1,),
                dtype=np.float32
            )
        })
        return space

    def _get_position_obs(self):
        z_ned = self.drone_state.kinematics_estimated.position.z_val
        altitude_m = -z_ned
        altitude_norm = np.clip(altitude_m / self.params["max_altitude"], 0.0, 1.0)
        return np.array([altitude_norm], dtype=np.float32)

    def _get_target_altitude_obs(self):
        target_norm = np.clip(self.params["target_altitude"] / self.params["max_altitude"], 0.0, 1.0)
        return np.array([target_norm], dtype=np.float32)

    def _get_extra_obs(self):
        direction_obs = np.array(self.params["direction"], dtype=np.float32)
        position_obs = self._get_position_obs()
        target_altitude_obs = self._get_target_altitude_obs()
        return {
            "direction": direction_obs,
            "position": position_obs,
            "target_altitude": target_altitude_obs
        }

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

        target_z = -self.params["target_altitude"]
        altitude_error = abs(pos[2] - target_z)
        r_altitude = -self.params["altitude_penalty"] * altitude_error

        reward += r_progress + r_lateral + r_altitude

        done = False
        info = {}
        r_collision = 0.0

        if self.state["collision"]:
            r_collision = -self.params["collision_fine"]
            if pos[2] < abs(0.2):
                r_collision = -self.params["collision_fine"] * 2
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
                f"altitude={r_altitude:+.3f} | "
                f"collision={r_collision:+.3f} | "
                f"total={reward:+.3f} | "
                f"dir={self.params['direction']} | "
                f"target_alt={self.params['target_altitude']:.2f} | "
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

    def reset(self, *, seed=None, options=None):
        super(DroneBaseEnv, self).reset(seed=seed, options=options)
        self.client.reset()

        self.reset_count += 1
        self.step_count = 0

        self._custom_reset()
        self._setup_flight()

        self._update_state()
        self.start_pos = np.array([
            self.state["position"].x_val,
            self.state["position"].y_val,
            self.state["position"].z_val,
        ])

        obs = self._get_obs()
        return obs, {}

    def _custom_reset(self):
        r = self.reset_count
        self.serverSock.send_bool(True)

        if not self.eval:
            angle_progress = min(r / self.params["angle_warmup_steps"], 1.0)
            alt_progress = min(r / self.params["altitude_warmup_steps"], 1.0)

            angle_range = angle_progress * (np.pi / 2)
            angle = np.random.uniform(-angle_range, angle_range)
            self.params["direction"] = [float(np.cos(angle)), float(np.sin(angle)), 0.0]

            alt_min = self.params["target_altitude_min"]
            alt_max = self.params["target_altitude_max"]
            alt_center = (alt_min + alt_max) / 2.0
            alt_half_range = alt_progress * (alt_max - alt_min) / 2.0
            self.params["target_altitude"] = float(
                np.random.uniform(alt_center - alt_half_range, alt_center + alt_half_range)
            )
        else:
            angle = np.random.uniform(-np.pi / 2, np.pi / 2)
            self.params["direction"] = [float(np.cos(angle)), float(np.sin(angle)), 0.0]
            self.params["target_altitude"] = float(
                np.random.uniform(self.params["target_altitude_min"], self.params["target_altitude_max"])
            )

        spawn_z_offset = np.random.uniform(-0.5, 0.5)
        spawn_z_ned = -(self.params["target_altitude"] + spawn_z_offset)
        self.spawn_pose = airsim.Vector3r(0.0, 0.0, spawn_z_ned)

        if self.log_info:
            self.logger.info(
                f"drone={self.drone_name} | "
                f"eval={self.eval} | "
                f"reset_count={self.reset_count:3d} | "
                f"direction={self.params['direction']} | "
                f"target_altitude={self.params['target_altitude']:.2f} | "
            )