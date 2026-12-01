import glob
import json
import os
import shutil

import gymnasium as gym
import mlflow
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import get_schedule_fn
from stable_baselines3.common.vec_env import VecTransposeImage, VecNormalize, DummyVecEnv

from drone_learning.logging_config import MetricsCallback, to_hparam, MLFlowOutputFormat

USE_REMOTE_MLFLOW = True

import os
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://192.168.88.115:9000"
os.environ["AWS_ACCESS_KEY_ID"] = "mlflow"
os.environ["AWS_SECRET_ACCESS_KEY"] = "mlflowflow"

if USE_REMOTE_MLFLOW:
    ML_FLOW_TRACKING_URI = "http://192.168.88.115:5000"
else:
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    ML_FLOW_TRACKING_URI = "mlruns"

class DroneTrainBase:
    def __init__(self, run_name, mlflow_params, ppo_params, drone_params, wrappers, log=True):
        self.run_name = run_name
        self.mlflow_params = mlflow_params
        self.ppo_params = ppo_params
        self.drone_params = drone_params
        self.wrappers = wrappers or []
        self.log = log

        self.env = None
        self.eval_env = None
        self.log_dir = None
        self.new_logger = None
        self.metrics_callback = None

    def make_vec_env(self, env_name):
        ppo_params = self.ppo_params
        drone_params = self.drone_params
        wrappers = self.wrappers
        run_name = self.run_name

        def _make(eval=False):
            env = gym.make(
                env_name,
                ip_address="127.0.0.1",
                image_shape=ppo_params["image_shape"],
                params=drone_params,
                run_name=run_name,
                eval=eval,
                camera_name=drone_params["camera_name"],
                log_info=self.log,
            )
            for wrapper_cls, kwargs in wrappers:
                env = wrapper_cls(env, **kwargs)
            return env

        self.env = VecTransposeImage(
            DummyVecEnv([lambda: _make(eval=False)])
        )
        self.env = VecNormalize(self.env, norm_obs=False, norm_reward=True, clip_reward=10.0)

        self.eval_env = VecTransposeImage(
            DummyVecEnv([lambda: Monitor(_make(eval=True))])
        )
        self.eval_env = VecNormalize(self.eval_env, norm_obs=False, norm_reward=False, clip_reward=10.0)

    def init_logger(self):
        if not self.log:
            self.new_logger = configure(None, ["stdout"])
            self.metrics_callback = MetricsCallback()
            return


        self.log_dir = f"./tb_logs/{self.run_name}"
        self.new_logger = configure(self.log_dir, ["stdout", "tensorboard"])
        os.makedirs(f"./models/{self.run_name}", exist_ok=True)
        os.makedirs(f"./models/{self.run_name}/images", exist_ok=True)
        self.metrics_callback = MetricsCallback()

        #TODO MLFLOW TEST

        mlflow.set_tracking_uri(ML_FLOW_TRACKING_URI)
        mlflow.set_experiment(self.mlflow_params["experiment_name"])
        mlflow.enable_system_metrics_logging()
        self.new_logger.output_formats.append(MLFlowOutputFormat())


    def make_model(self, extractor_class, extractor_kwargs=None):
        self.model = PPO(
            "MultiInputPolicy",
            self.env,
            learning_rate=self.ppo_params["learning_rate"],
            batch_size=self.ppo_params["batch_size"],
            n_steps=self.ppo_params["n_steps"],
            n_epochs=self.ppo_params["n_epochs"],
            gamma=self.ppo_params["gamma"],
            gae_lambda=self.ppo_params["gae_lambda"],
            clip_range=self.ppo_params["clip_range"],
            ent_coef=self.ppo_params["ent_coef"],
            vf_coef=self.ppo_params["vf_coef"],
            max_grad_norm=self.ppo_params["max_grad_norm"],
            device="cuda",
            tensorboard_log="./tb_logs/",
            verbose=1,
            policy_kwargs={
                "features_extractor_class": extractor_class,
                "features_extractor_kwargs": extractor_kwargs or {},
            }
        )
        self.model.set_logger(self.new_logger)

    def load_model(self, checkpoint_path, lr=None, clip_range=None):
        custom_objects = {}
        if lr is not None:
            custom_objects["learning_rate"] = lr
        if clip_range is not None:
            custom_objects["clip_range"] = clip_range

        self.model = PPO.load(
            checkpoint_path,
            env=self.env,
            device="cuda",
            custom_objects=custom_objects,
            tensorboard_log="./tb_logs/",
            verbose=1,
        )

        if lr is not None:
            self.model.learning_rate = lr
            self.model.lr_schedule = get_schedule_fn(lr)
        if clip_range is not None:
            self.model.clip_range = get_schedule_fn(clip_range)

        self.model.set_logger(self.new_logger)

    def save_params(self):
        if not self.log:
            return

        wrapper_params = {
            wrapper_cls.__name__: kwargs
            for wrapper_cls, kwargs in self.wrappers
        }
        all_params = {**self.ppo_params, **self.drone_params, "wrappers": wrapper_params}
        all_params_clean = {k: to_hparam(v) for k, v in all_params.items()}
        with open(f"./models/{self.run_name}/params.json", "w") as fp:
            json.dump(all_params_clean, fp, indent=4)


        flat_params = self._flatten_params(all_params_clean)
        mlflow.log_params(flat_params)

    @staticmethod
    def _flatten_params(d, parent_key=""):
        flat = {}
        for k, v in d.items():
            key = f"{parent_key}.{k}" if parent_key else k
            if isinstance(v, dict):
                flat.update(DroneTrainBase._flatten_params(v, key))
            else:
                flat[key] = v
        return flat

    def train(self):
        callbacks = [self.metrics_callback]

        if self.log:
            eval_callback = EvalCallback(
                self.eval_env,
                n_eval_episodes=5,
                best_model_save_path=f"./models/{self.run_name}",
                log_path=f"./models/{self.run_name}",
                eval_freq=self.ppo_params["n_steps"],
            )
            callbacks.append(eval_callback)

        if mlflow.active_run():
            mlflow.end_run()

        run_ctx = mlflow.start_run(run_name=self.run_name) if self.log else None
        if run_ctx:
            run_ctx.__enter__()
            mlflow.set_tags(self.mlflow_params["tags"])
            mlflow.set_tag("mlflow.note.content", self.mlflow_params["note"])

        self.save_params()

        try:
            self.model.learn(
                total_timesteps=self.ppo_params["total_timesteps"],
                callback=callbacks,
            )
            if self.log:
                self.model.save(f"./models/{self.run_name}/model_final")
                mlflow.log_artifact(f"./models/{self.run_name}/model_final.zip")

                best_model_path = f"./models/{self.run_name}/best_model.zip"
                if os.path.exists(best_model_path):
                    mlflow.log_artifact(best_model_path)
        finally:
            if self.log:
                self._move_tb_logs()
                self.model.save(f"./models/{self.run_name}/model_interrupted")
                try:
                    mlflow.log_artifact(f"./models/{self.run_name}/model_interrupted.zip")
                except Exception as e:
                    print(f"mlflow log_artifact FAILED: {e}", flush=True)
            if run_ctx:
                run_ctx.__exit__(None, None, None)


    def _move_tb_logs(self):
        for subdir in glob.glob(f"{self.log_dir}/*/"):
            for f in glob.glob(f"{subdir}events.out.tfevents.*"):
                shutil.move(f, self.log_dir)
            shutil.rmtree(subdir)