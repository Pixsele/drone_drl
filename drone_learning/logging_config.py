import logging
import sys
from collections import defaultdict, deque
from pathlib import Path

import mlflow
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter


def to_hparam(v):
    if isinstance(v, tuple):
        return str(v)
    if isinstance(v, bool):
        return v
    if hasattr(v, '__float__'):
        return float(v)
    return str(v)

class MLFlowOutputFormat(KVWriter):
    def write(self, key_values, key_excluded, step=0):
        metrics = {}
        for key, value in key_values.items():
            try:
                metrics[key.replace("/", "_")] = float(value)
            except (TypeError, ValueError):
                continue
        if metrics:
            mlflow.log_metrics(metrics, step=step)

    def close(self):
        pass


class MetricsCallback(BaseCallback):
    def __init__(self, verbose=0, window=20):
        super().__init__(verbose)
        self.episode_metrics = []
        self.window = window
        self.ep_buffers = defaultdict(lambda: deque(maxlen=window))

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "success" not in info:
                continue

            self.episode_metrics.append({
                "success":   float(info.get("success", False)),
                "collision": float(info.get("collision", False)),
                "stall":     float(info.get("stall", False)),
            })
            window = self.episode_metrics[-self.window:]

            self.logger.record("metrics/success_rate",
                sum(m["success"] for m in window) / len(window))
            self.logger.record("metrics/collision_rate",
                sum(m["collision"] for m in window) / len(window))
            self.logger.record("metrics/stall_rate",
                sum(m["stall"] for m in window) / len(window))

            for key, val in info.items():
                if key.startswith("ep/") and val is not None:
                    self.ep_buffers[key].append(float(val))

            for key, buf in self.ep_buffers.items():
                if buf:
                    self.logger.record(key, float(np.mean(buf)))

        return True


def setup_logger(name: str = "drone_ppo", run_name:str = "test") -> logging.Logger:
    logger = logging.getLogger(name)

    #TODO path fix
    log_file = f"C:/Prog/drone_drl/drone_learning/train/tb_logs/{run_name}/logs.log"

    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    file_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(filename)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_formatter = logging.Formatter(
        fmt="%(levelname)s | %(message)s"
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger