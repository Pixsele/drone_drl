import numpy as np
from stable_baselines3 import PPO
from ultralytics import YOLO


class RLTest:
    def __init__(self, checkpoint: str):
        self.model = self._model_loader(checkpoint)

    def _model_loader(self, checkpoint):
        model = PPO.load(checkpoint)
        print(f"Model loaded from: {checkpoint}")
        print(f"Model observation space: {model.observation_space}")
        print(f"Model action space: {model.action_space}")
        return model

    def _obs(self):
        raise NotImplementedError

    def predict(self):
        """
        :return:
        3 числа от -1 до 1
        """
        obs = self._obs()
        action, _states = self.model.predict(obs, deterministic=True)
        return action

class RLTest_Direction(RLTest):
    def __init__(self, checkpoint: str, target_altitude: float, max_altitude: float, angle_deg: float):
        self._target_altitude = target_altitude
        self._max_altitude = max_altitude
        self._angle_deg = angle_deg
        super().__init__(checkpoint)

    def _obs(self):
        raw_image = self._get_camera_frame()
        direction = self._get_direction()
        position = self._get_position_obs()
        target_altitude = self._get_target_altitude_obs()

        obs = {
            "image": raw_image.transpose(2, 0, 1),
            "direction": direction,
            "position": position,
            "target_altitude": target_altitude,
        }
        return obs

    def _get_direction(self):
        """
        Целевое направление полёта, shape (3,), dtype float32, нормированный вектор.
        direction = [cos(angle), sin(angle), 0.0]
        """
        angle_rad = np.deg2rad(self._angle_deg)
        direction = np.array([np.cos(angle_rad), np.sin(angle_rad), 0.0], dtype=np.float32)
        return direction

    def _get_target_altitude_obs(self):
        """
        Нормированная целевая высота, shape (1,), dtype float32.
        """
        target_norm = np.clip(self._target_altitude/ self._max_altitude, 0.0, 1.0)
        return target_norm

    def _get_camera_frame(self):
        """
        Изображение (128, 128, 3) с дрона, uint8, HWC
        """
        raise NotImplementedError

    def _get_position_obs(self):
        """
        Нормированная текущая высота дрона, shape (1,), dtype float32.
        altitude_norm = clip(current_altitude / max_altitude, 0.0, 1.0)
        """
        raise NotImplementedError


class RLTest_QR(RLTest):
    def __init__(self, checkpoint: str, yolo_model: str):
        self.yolo = YOLO(yolo_model)
        super().__init__(checkpoint)

    def _obs(self):
        raw_image = self._get_camera_frame()
        proprio = self._get_proprio_state()
        qr_pos = self._detect_qr(raw_image)

        obs = {
            "image": raw_image.transpose(2,0,1),
            "qr_pos": qr_pos,
            "proprio": proprio,
        }
        return obs

    def _detect_qr(self, image):
        results = self.yolo.predict(image, conf=0.25, imgsz=256, verbose=False)
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        best_i = int(result.boxes.conf.argmax())
        cx_n, cy_n, bw_n, bh_n = result.boxes.xywhn[best_i].cpu().numpy()
        dx = (cx_n - 0.5) * 2.0
        dy = (cy_n - 0.5) * 2.0
        bbox_size = float(np.clip(bw_n * bh_n, 0.0, 1.0))
        if bbox_size >= 0.85:
            dx, dy, bbox_size = 0.0, 0.0, 1.0
        return np.array([dx, dy, bbox_size, 1.0], dtype=np.float32)


    def _get_camera_frame(self):
        """
        Изображение (256x256x3) с дрона, unit8, HWC
        """
        raise NotImplementedError

    def _get_proprio_state(self):
        """
        Cостояние дрона shape (7,), float32:
        [sin(yaw),
         cos(yaw),
         roll,
         pitch,
         vx,
         vy,
         vz]

        yaw, roll, pitch - в радианах
        vx, vy, vz - линейная скорость, м/с
        """
        raise NotImplementedError


