import json
import os

import gymnasium as gym
import mlflow
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from drone_learning.logging_config import to_hparam
from drone_learning.train.drone_train_base import DroneTrainBase, ML_FLOW_TRACKING_URI

class DroneTestBase:
    def __init__(self, run_name, mlflow_params, test_params, drone_params, wrappers=None, log=True):
        self.run_name = run_name
        self.mlflow_params = mlflow_params
        self.test_params = test_params
        self.drone_params = {**drone_params, "record_episode": True}
        self.wrappers = wrappers or []
        self.log = log

        self.out_dir = f"./tests/{run_name}"
        self.env = None
        self.model = None
        self.episodes = []
        self.steps = []

    def make_env(self, env_name):
        env = gym.make(
            env_name,
            ip_address="127.0.0.1",
            image_shape=self.test_params["image_shape"],
            params=self.drone_params,
            run_name=self.run_name,
            eval=True,
            camera_name=self.drone_params["camera_name"],
            log_info=self.test_params.get("log_info", False),
        )
        for wrapper_cls, kwargs in self.wrappers:
            env = wrapper_cls(env, **kwargs)
        self.env = env

    def load_model(self, checkpoint_path):
        self.model = PPO.load(checkpoint_path, device="cuda")

    def run_episode(self, scenario, seed):
        np.random.seed(seed)  # env использует глобальный np.random
        options = {k: v for k, v in scenario.items() if k != "name"}

        obs, _ = self.env.reset(seed=seed, options=options)
        done = False
        info = {}
        while not done:
            action, _ = self.model.predict(obs, deterministic=self.test_params["deterministic"])
            obs, _, terminated, truncated, info = self.env.step(action)
            done = terminated or truncated
        return info

    def run(self, scenarios):
        os.makedirs(self.out_dir, exist_ok=True)
        self._save_params(scenarios)

        run_ctx = None
        if self.log:
            os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://192.168.88.115:9000"
            os.environ["AWS_ACCESS_KEY_ID"] = "mlflow"
            os.environ["AWS_SECRET_ACCESS_KEY"] = "mlflowflow"
            mlflow.set_tracking_uri(ML_FLOW_TRACKING_URI)
            mlflow.set_experiment(self.mlflow_params["experiment_name"])
            if mlflow.active_run():
                mlflow.end_run()
            run_ctx = mlflow.start_run(run_name=self.run_name)
            mlflow.set_tags({
                **self.mlflow_params["tags"],
                "checkpoint": self.test_params["checkpoint_path"],
                "ue_scenario": self.test_params["ue_scenario"],
            })
            mlflow.set_tag("mlflow.note.content", self.mlflow_params["note"])
            mlflow.log_params(DroneTrainBase._flatten_params(self._all_params(scenarios)))

        try:
            for sc in scenarios:
                for seed in self.test_params["seeds"]:
                    info = self.run_episode(sc, seed)
                    episode_id = f"{sc['name']}__s{seed}"

                    self.episodes.append({
                        "episode_id": episode_id,
                        "scenario": sc["name"],
                        "ue_scenario": self.test_params["ue_scenario"],
                        "seed": seed,
                        **info["episode_summary"],
                    })
                    self.steps.extend(
                        {"episode_id": episode_id, **row} for row in info["episode_log"]
                    )

                    s = info["episode_summary"]
                    print(f"[{sc['name']} seed={seed}] {s['reason']} steps={s['steps']}", flush=True)

                self._save()  # после каждого сценария, чтобы не потерять данные при падении
        finally:
            self._save()
            if run_ctx:
                mlflow.log_artifacts(self.out_dir)
                mlflow.end_run()

    def _save(self):
        if self.episodes:
            pd.DataFrame(self.episodes).to_csv(f"{self.out_dir}/episodes.csv", index=False)
        if self.steps:
            pd.DataFrame(self.steps).to_csv(f"{self.out_dir}/steps.csv", index=False)

    def _all_params(self, scenarios):
        wrapper_params = {cls.__name__: kw for cls, kw in self.wrappers}
        return {
            k: to_hparam(v) for k, v in {
                **self.test_params,
                **self.drone_params,
                "wrappers": wrapper_params,
            }.items()
        }

    def _save_params(self, scenarios):
        with open(f"{self.out_dir}/params.json", "w", encoding="utf-8") as fp:
            json.dump({"params": self._all_params(scenarios), "scenarios": scenarios},
                      fp, indent=4, ensure_ascii=False, default=str)