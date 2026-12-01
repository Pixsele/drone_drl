import copy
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
        # self.serverSock.send_bool(True)
        self.serverSock.send_int(-1)
        time.sleep(0.5)

        # --- сырые данные для анализа ---
        self.record = bool(self.params.get("record_episode", False))
        self._base_params = copy.deepcopy(self.params)   # для восстановления после сценария
        self._ep_log = []
        self._reward_parts = {}

    def __del__(self):
        try:
            self.client.reset()
        except Exception:
            pass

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

        self._reward_parts = {
            "r_progress": float(r_progress),
            "r_lateral": float(r_lateral),
            "r_altitude": float(r_altitude),
            "r_collision": float(r_collision),
            "r_target": 0.0,
        }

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
                self._reward_parts["r_target"] = float(self.params["target_reward"])
                terminated = True
                info["success"] = True
                info["collision"] = False

            if self.step_count >= self.params["max_steps"]:
                truncated = True
                info["success"] = False
                info["collision"] = False

        if self.record:
            self._record_step(action, reward)
            if terminated or truncated:
                info["episode_log"] = self._ep_log
                info["episode_summary"] = self._episode_summary(info)

        self.step_count += 1
        return obs, reward, terminated, truncated, info


    def _record_step(self, action, reward):
        k = self.drone_state.kinematics_estimated
        p, v, w = k.position, k.linear_velocity, k.angular_velocity
        roll, pitch, yaw = self._quat_to_euler(k.orientation)
        a = np.asarray(action, dtype=np.float32).ravel()

        self._ep_log.append({
            "step": self.step_count,
            "t_ns": int(self.drone_state.timestamp),
            "x": p.x_val, "y": p.y_val, "z": p.z_val,
            "vx": v.x_val, "vy": v.y_val, "vz": v.z_val,
            "wx": w.x_val, "wy": w.y_val, "wz": w.z_val,
            "roll": roll, "pitch": pitch, "yaw": yaw,
            "a0": float(a[0]), "a1": float(a[1]), "a2": float(a[2]),
            **self._reward_parts,
            "reward": float(reward),
            "collision": bool(self.state["collision"]),
        })

    def _episode_summary(self, info):
        if info.get("success"):
            reason = "success"
        elif info.get("collision"):
            reason = "collision"
        else:
            reason = "timeout"

        collision_object = ""
        if info.get("collision"):
            collision_object = self.client.simGetCollisionInfo(vehicle_name=self.drone_name).object_name

        d = self.params["direction"]
        w = self._wind
        return {
            "reason": reason,
            "success": bool(info.get("success", False)),
            "collision": bool(info.get("collision", False)),
            "collision_object": collision_object,
            "steps": self.step_count + 1,
            "dir_x": d[0], "dir_y": d[1], "dir_z": d[2],
            "target_altitude": self.params["target_altitude"],
            "target_distance": self.params["target_distance"],
            "max_steps": self.params["max_steps"],
            "start_x": float(self.start_pos[0]),
            "start_y": float(self.start_pos[1]),
            "start_z": float(self.start_pos[2]),
            "wind_x": float(w[0]), "wind_y": float(w[1]), "wind_z": float(w[2]),
            "ue_seed": self._ue_seed,
        }

    def reset(self, *, seed=None, options=None):
        super(DroneBaseEnv, self).reset(seed=seed, options=options)
        self._ue_seed = int(options.get("ue_seed", seed)) if (options and seed is not None) else -1
        self.client.reset()

        self.reset_count += 1
        self.step_count = 0

        self._custom_reset(options)
        self._setup_flight()

        self._update_state()
        self.start_pos = np.array([
            self.state["position"].x_val,
            self.state["position"].y_val,
            self.state["position"].z_val,
        ])

        self._ep_log = []
        self._reward_parts = {}

        obs = self._get_obs()
        return obs, {}

    def _custom_reset(self, options=None):
        r = self.reset_count
        # self.serverSock.send_bool(True)
        self.serverSock.send_int(self._ue_seed)

        spawn_z_offset = None

        if options:
            # фиксированный тестовый сценарий:
            # {"direction_deg": float, "target_altitude": float,
            #  "spawn_z_offset": float (опц.), "params": {...} (опц. переопределения params)}
            self.params.update(copy.deepcopy(self._base_params))
            angle = np.radians(options["direction_deg"])
            self.params["direction"] = [float(np.cos(angle)), float(np.sin(angle)), 0.0]
            self.params["target_altitude"] = float(options["target_altitude"])
            self.params.update(options.get("params", {}))
            spawn_z_offset = options.get("spawn_z_offset")

        elif not self.eval:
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

        opts = options or {}

        if spawn_z_offset is None:
            spawn_z_offset = np.random.uniform(-0.5, 0.5)
        spawn_z_ned = -(self.params["target_altitude"] + spawn_z_offset)
        sx, sy = opts.get("spawn_xy", (0.0, 0.0))
        self.spawn_pose = airsim.Vector3r(float(sx), float(sy), spawn_z_ned)

        wx, wy, wz = opts.get("wind", (0.0, 0.0, 0.0))
        self.client.simSetWind(airsim.Vector3r(float(wx), float(wy), float(wz)))
        self._wind = (wx, wy, wz)

        if self.log_info:
            self.logger.info(
                f"drone={self.drone_name} | "
                f"eval={self.eval} | "
                f"reset_count={self.reset_count:3d} | "
                f"direction={self.params['direction']} | "
                f"target_altitude={self.params['target_altitude']:.2f} | "
            )

    @staticmethod
    def _quat_to_euler(q):
        w, x, y, z = q.w_val, q.x_val, q.y_val, q.z_val
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float(roll), float(pitch), float(yaw)