import cv2
import numpy as np

from envs import DroneBaseEnv

from gymnasium import spaces

import sim.cosysairsim as airsim


class DroneLandEnv(DroneBaseEnv):
    def __init__(self, ip_address, image_shape, params, run_name, camera_name=0, eval=False, log_image=True, show_image=False, show_debug=False, log_info=True):
        super().__init__(ip_address, image_shape, params, run_name, camera_name, eval, log_image, show_image, log_info)
        self.show_debug = show_debug
        self.spawn_pose = airsim.Vector3r(0.0, 0.0, -7.5)
        self.start_pos = self.spawn_pose

        self.land_z = self.params["land_z"]

        self.state["prev_height"] = None
        self.state["last_qr_obs"] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _build_action_space(self):
        space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )
        return space

    def _build_obs_space(self):
        space = spaces.Dict({
            "image": spaces.Box(
                low=0,
                high=255,
                shape=self.image_shape,
                dtype=np.uint8
            ),
            "qr_pos": spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(4,),
                dtype=np.float32
            ),
            "proprio": spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(7,),
                dtype=np.float32
            ),
        })
        return space

    def _get_extra_obs(self):
        self.state["last_qr_obs"] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        if self.show_debug:
            self._debug_view()

        return {
            "qr_pos": self.state["last_qr_obs"],
            "proprio": self._get_proprio(),
        }

    def _height(self):
        return self.land_z - self.state["position"].z_val

    def _kinematics(self):
        kin = self.client.getMultirotorState(
            vehicle_name=self.drone_name
        ).kinematics_estimated
        vz = kin.linear_velocity.z_val
        roll, pitch, yaw = airsim.utils.quaternion_to_euler_angles(kin.orientation)
        return vz, roll, pitch

    def _get_proprio(self):
        kin = self.client.getMultirotorState(
            vehicle_name=self.drone_name
        ).kinematics_estimated
        roll, pitch, yaw = airsim.utils.quaternion_to_euler_angles(kin.orientation)
        v = kin.linear_velocity
        return np.array([
            np.sin(yaw), np.cos(yaw),
            roll, pitch,
            v.x_val, v.y_val, v.z_val,
        ], dtype=np.float32)

    def _compute_reward(self):
        height = self._height()
        vz, roll, pitch = self._kinematics()

        if self.state["prev_height"] is None:
            r_progress = 0.0
        else:
            r_progress = (self.state["prev_height"] - height) \
                         * self.params["progress_reward"]
        self.state["prev_height"] = height

        soft_zone = self.params["soft_zone"]
        if height < soft_zone:
            r_soft = -abs(vz) * self.params["soft_penalty"]
        else:
            r_soft = 0.0

        r_stab = -(roll ** 2 + pitch ** 2) * self.params["stab_penalty"]

        reward = r_progress + r_soft + r_stab
        done = False
        info = {}

        if self.state["collision"]:
            soft_vz = self.params["soft_vz_threshold"]
            land_thr = self.params["land_threshold"]
            if height < land_thr and abs(vz) < soft_vz:
                reward += self.params["land_reward"]
                done = True
                info = {"success": True}
            else:
                reward -= self.params["collision_fine"]
                done = True
                info = {"success": False, "collision": True}

        if self.log_info:
            self.logger.debug(
                f"step={self.step_count} | "
                f"height={height:.2f} | vz={vz:.2f} | "
                f"roll={roll:+.2f} pitch={pitch:+.2f} | "
                f"progress={r_progress:+.3f} | "
                f"soft={r_soft:+.3f} | "
                f"stab={r_stab:+.3f} | "
                f"total={reward:+.3f} | done={done} | info={info}"
            )

        return reward, done, info

    def step(self, action):
        self._do_action(action)
        obs = self._get_obs()
        reward, done, info = self._compute_reward()

        if self.step_count >= self.params["max_steps"]:
            truncated = True
            info.setdefault("success", False)
        else:
            truncated = False

        self.step_count += 1
        return obs, reward, done, truncated, info

    def reset(self, *, seed=None, options=None):
        self.state["prev_height"] = None
        self.state["last_qr_obs"] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)


        z = -float(np.random.uniform(
            self.params["spawn_z_min"],
            self.params["spawn_z_max"]
        ))

        drift = self.params["spawn_xy_drift"]
        x = float(np.random.uniform(-drift, drift))
        y = float(np.random.uniform(-drift, drift))
        self.spawn_pose = airsim.Vector3r(x, y, z)

        self.start_pos = self.spawn_pose

        obs, info = super().reset(seed=seed, options=options)

        self.state["prev_height"] = self._height()
        return obs, info

    def _debug_view(self):
        responses = self.client.simGetImages(
            [self.image_request], vehicle_name=self.drone_name
        )
        image = self._get_image(responses)
        vis = cv2.resize(image.copy(), (256, 256), interpolation=cv2.INTER_NEAREST)
        height = self._height()
        cv2.putText(vis, f"h={height:.2f}", (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.imshow("Descent view", vis)
        cv2.waitKey(1)

    def _custom_reset(self):
        if self.log_info:
            self.logger.info(
                f"drone={self.drone_name} | "
                f"eval={self.eval} | "
                f"reset_count={self.reset_count:3d} | "
                f"spawn_pose={self.spawn_pose} | "
            )