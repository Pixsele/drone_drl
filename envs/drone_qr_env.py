import math
import time

import cv2
import numpy as np
from ultralytics import YOLO

from data_transfer.udp_sock import UEDataReceiverUDP, UEDataSenderUDP
from envs import DroneBaseEnv

from gymnasium import spaces

import sim.cosysairsim as airsim


class DroneDirectionQREnv(DroneBaseEnv):
    def __init__(self,
                 ip_address,
                 image_shape,
                 params,
                 run_name,
                 camera_name=0,
                 eval=False,
                 log_image=True, #log images
                 show_image=False, #debug image
                 show_debug=False, #debug qr detector
                 log_info=True, #log metrics
                 ):
        super().__init__(ip_address, image_shape, params, run_name, camera_name, eval, log_image, show_image, log_info)
        self.spawn_pose = airsim.Vector3r(0.0, 0.0, -7.5)
        self.start_pos = self.spawn_pose
        self.state["prev_delta_to_qr"] = np.zeros(3)
        self.state["last_qr_obs"] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        self.show_debug = show_debug

        self.state["vz"] = 0.0
        self.state["roll"] = 0.0
        self.state["pitch"] = 0.0

        self.land_z = self.params["land_z"]

        self.miss_count = 0
        self.last_seen_obs = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        self.yolo = YOLO(self.params["yolo_model"])

        self.clientSock = UEDataReceiverUDP()
        self.serverSock = UEDataSenderUDP()
        self.serverSock.send_bool(True)
        time.sleep(0.5)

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

    def _build_action_space(self):
        space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )
        return space

    def _detect_qr(self, image):
        h, w = image.shape[:2]

        results = self.yolo.predict(image, conf=0.25, imgsz=256, verbose=False)
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            obs = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            best_i = int(result.boxes.conf.argmax())
            xywhn = result.boxes.xywhn[best_i].cpu().numpy()
            cx_n, cy_n, bw_n, bh_n = xywhn

            dx = (cx_n - 0.5) * 2.0
            dy = (cy_n - 0.5) * 2.0

            bbox_size = float(np.clip(bw_n * bh_n, 0.0, 1.0))

            if bbox_size >= 0.85:
                dx, dy, bbox_size = 0.0, 0.0, 1.0

            obs = np.array([dx, dy, bbox_size, 1.0], dtype=np.float32)

        if self.show_debug:
            vis = image.copy()
            cv2.circle(vis, (w // 2, h // 2), 5, (0, 0, 255), -1)

            if obs[3] > 0.5:
                cx_px = int((obs[0] / 2.0 + 0.5) * w)
                cy_px = int((obs[1] / 2.0 + 0.5) * h)
                xywhn = result.boxes.xywhn[int(result.boxes.conf.argmax())].cpu().numpy()
                cx_n, cy_n, bw_n, bh_n = xywhn
                x1 = int((cx_n - bw_n / 2) * w)
                y1 = int((cy_n - bh_n / 2) * h)
                x2 = int((cx_n + bw_n / 2) * w)
                y2 = int((cy_n + bh_n / 2) * h)
                conf = float(result.boxes.conf[int(result.boxes.conf.argmax())].cpu())

                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 80), 2)
                cv2.circle(vis, (cx_px, cy_px), 5, (0, 220, 255), -1)
                cv2.line(vis, (w // 2, h // 2), (cx_px, cy_px), (255, 200, 0), 1)
                cv2.putText(vis, f"conf={conf:.2f}", (x1, max(0, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 80), 2)
            else:
                cv2.putText(vis, "NO DETECT", (w // 2 - 60, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.putText(vis, f"dx={obs[0]:+.2f} dy={obs[1]:+.2f} s={obs[2]:.3f} v={int(obs[3])}",
                        (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.imshow("YOLO detect", vis)
            cv2.waitKey(1)
        return obs

    def _get_proprio(self):
        kin = self.client.getMultirotorState(
            vehicle_name=self.drone_name
        ).kinematics_estimated
        roll, pitch, yaw = airsim.utils.quaternion_to_euler_angles(kin.orientation)
        v = kin.linear_velocity

        self.state["vz"] = v.z_val
        self.state["roll"] = roll
        self.state["pitch"] = pitch

        return np.array([
            np.sin(yaw), np.cos(yaw),
            roll, pitch,
            v.x_val, v.y_val, v.z_val,
        ], dtype=np.float32)

    def _get_extra_obs(self):
        responses = self.client.simGetImages([self.image_request], vehicle_name=self.drone_name)
        image = self._get_image(responses)

        qr_obs = self._detect_qr(image)

        if qr_obs[3] > 0.5:
            self.miss_count = 0
            self.last_seen_obs = qr_obs
            smoothed = qr_obs
        elif self.miss_count < self.params["vis_hold"]:
            self.miss_count += 1
            smoothed = self.last_seen_obs
        else:
            smoothed = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        self.state["last_qr_obs"] = smoothed

        return {
            "qr_pos": self.state["last_qr_obs"],
            "proprio": self._get_proprio(),
        }

    def _compute_reward(self):
        qr_pose = self.client.simGetObjectPose("BP_Domain_QR0")
        qr_pos = np.array([
            qr_pose.position.x_val,
            qr_pose.position.y_val,
            qr_pose.position.z_val,
        ])

        drone_pos = np.array([
            self.state["position"].x_val,
            self.state["position"].y_val,
            self.state["position"].z_val,
        ])

        delta = qr_pos - drone_pos
        dist = np.linalg.norm(delta)

        dist_xy = np.linalg.norm(delta[:2])
        dist_z = abs(delta[2])

        if self.state["prev_delta_to_qr"] is None:
            r_progress = 0.0
            r_descent = 0.0
        else:
            prev_delta = self.state["prev_delta_to_qr"]
            prev_dist_xy = np.linalg.norm(prev_delta[:2])
            prev_dist_z = abs(prev_delta[2])

            r_progress = (prev_dist_xy - dist_xy) * self.params["progress_reward"]

            if dist_xy < self.params["descent_xy_threshold"]:
                r_descent = (prev_dist_z - dist_z) * self.params["descent_reward"]
            else:
                r_descent = 0.0

        self.state["prev_delta_to_qr"] = delta.copy()

        qr_visible = self.state["last_qr_obs"][3]

        r_dist = -max(0.0, dist - self.start_dist) * self.params["dist_penalty"]

        r_visible = self.params["visible_reward"] if qr_visible else -self.params["invisible_penalty"]

        vz = self.state["vz"]
        roll = self.state["roll"]
        pitch = self.state["pitch"]

        soft_zone = self.params["soft_zone"]
        if dist < soft_zone:
            excess_vz = max(0.0, abs(vz) - self.params["soft_vz_threshold"])
            r_soft = -excess_vz * self.params["soft_penalty"]
        else:
            r_soft = 0.0

        r_stab = -(roll ** 2 + pitch ** 2) * self.params["stab_penalty"]

        r_time = -self.params["time_penalty"]

        reward = r_progress + r_descent + r_dist + r_visible + r_soft + r_stab + r_time
        done = False
        info = {}

        if self.state["collision"]:
            done = True
            land_threshold = self.params["land_threshold"]
            soft_vz_threshold = self.params["soft_vz_threshold"]

            if dist < land_threshold:
                center_factor = 1.0 - dist / land_threshold
                soft_factor = max(0.0, 1.0 - abs(vz) / soft_vz_threshold)
                landing_bonus = self.params["land_reward"] * center_factor * soft_factor
                reward += landing_bonus
                info = {"success": abs(vz) < soft_vz_threshold}
            else:
                distance_factor = min(1.0, dist / self.params["collision_scale"])
                reward -= self.params["collision_fine"] * distance_factor
                info = {"success": False, "collision": True}

        self.state["dist"] = dist

        self.ep_steps += 1
        self.ep_vis += int(qr_visible)
        self.ep_min_dist = min(self.ep_min_dist, dist)
        self.ep_rsum["progress"] += r_progress
        self.ep_rsum["descent"] += r_descent
        self.ep_rsum["dist"] += r_dist
        self.ep_rsum["visible"] += r_visible
        self.ep_rsum["soft"] += r_soft
        self.ep_rsum["stab"] += r_stab
        self.ep_rsum["time"] += r_time

        if self.log_info:
            self.logger.debug(
                f"step={self.step_count} | "
                f"dist={dist:.2f} | dist_xy={dist_xy:.2f} | dist_z={dist_z:.2f} | "
                f"start_dist={self.start_dist:.2f} | "
                f"qr_visible={qr_visible} | vz={vz:.2f} | "
                f"progress={r_progress:+.3f} | descent={r_descent:+.3f} | "
                f"r_dist={r_dist:+.3f} | "
                f"r_visible={r_visible:+.3f} | "
                f"r_soft={r_soft:+.3f} | "
                f"r_stab={r_stab:+.3f} | "
                f"r_time={r_time:+.3f} | "
                f"total={reward:+.3f} | "
                f"done={done} | info={info}"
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

        if done or truncated:
            info["ep/min_dist"] = float(self.ep_min_dist)
            info["ep/final_dist"] = float(self.state["dist"])
            info["ep/vis_frac"] = self.ep_vis / max(1, self.ep_steps)
            info["ep/touchdown_vz"] = abs(self.state["vz"])
            info.update({f"ep/r_{k}": v for k, v in self.ep_rsum.items()})

        self.step_count += 1
        return obs, reward, done, truncated, info

    def reset(self, *, seed=None, options=None):
        self.state["prev_delta_to_qr"] = None
        self.state["last_qr_obs"] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._reset_ep_metrics()

        z = -float(np.random.uniform(
            self.params["spawn_z_min"],
            self.params["spawn_z_max"]
        ))

        drift = self._compute_max_drift(z)

        # drift = self.params["spawn_xy_drift"]
        x = float(np.random.uniform(-drift, drift))
        y = float(np.random.uniform(-drift, drift))
        self.spawn_pose = airsim.Vector3r(x, y, z)

        obs, info = super().reset(seed=seed, options=options)

        qr_pose = self.client.simGetObjectPose("BP_Domain_QR0")
        qr_pos = np.array([
            qr_pose.position.x_val,
            qr_pose.position.y_val,
            qr_pose.position.z_val,
        ])

        drone_pos = np.array([
            self.state["position"].x_val,
            self.state["position"].y_val,
            self.state["position"].z_val
        ])
        self.start_dist = np.linalg.norm(qr_pos - drone_pos)
        return obs, info

    def _reset_ep_metrics(self):
        self.ep_steps = 0
        self.ep_vis = 0
        self.ep_min_dist = np.inf
        self.ep_rsum = {"progress": 0.0, "descent": 0.0,"dist": 0.0, "visible": 0.0, "soft": 0.0, "stab": 0.0, "time": 0.0}

    def _custom_reset(self):
        self.serverSock.send_bool(True)
        self.serverSock.send_bool(True)
        if self.log_info:
            self.logger.info(
                f"drone={self.drone_name} | "
                f"eval={self.eval} | "
                f"reset_count={self.reset_count:3d} | "
                f"spawn_pose={self.spawn_pose} | "
            )

    def _compute_max_drift(self, z):
        half_fov = math.radians(self.params["camera_fov"] / 2)
        m_per_px = (2 * z * math.tan(half_fov)) / self.params["img_width"]
        marker_px = self.params["marker_size_m"] / m_per_px

        if marker_px < self.params["min_marker_px"]:
            return 0.0

        fov_limit = z * math.tan(half_fov) * self.params["fov_drift_margin"]
        return fov_limit