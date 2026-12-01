"""
Валидация 7 вариантов (без шума, комбинированная, Gaussian, квантование, радиальное искажение,
DomainRandom, Depth Anything) на одинаковых физических сценариях.

Запуск всех моделей (каждая в отдельном процессе: свои UDP-сокеты, своя VRAM под DA):
    python drone_test_validation.py
Одна модель:
    python drone_test_validation.py --model gauss --group <имя_группы>

Результат: tests/<group>/
    episodes.csv      — одна строка на эпизод, все модели
    eval_config.json  — сцена, сценарии, seeds, критерии завершения, обработка входа, чекпоинты + sha256
    <model>/          — сырые выходы DroneTestBase (episodes.csv, steps.csv, params.json),
                        preflight.json и preflight.png (кадр на входе политики)
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from stable_baselines3 import PPO

from drone_learning.logging_config import setup_logger
from drone_learning.train.tests.drone_test_base import DroneTestBase
from drone_learning.wrappers.augmentation_obs import (
    RgbToDepthWrapper, GaussianNoiseWrapper, DepthQuantizationWrapper, DistortionWrapper,
    RandomShiftWrapper, SaltPepperWrapper, CutWrapper,
)
from envs import *  # noqa: F401,F403  регистрация gym-env

# ======================= ЕДИНЫЕ НАСТРОЙКИ ПРОВЕРКИ =======================
CKPT_NAME = "model_final.zip"   # один тип чекпоинта для всех семи
ENV_ID = "drone-env-direction"
UE_SCENARIO = "obstacle_room_2"  # уровень, загруженный в UE — один на все модели
SEEDS = [0, 1, 2]               # одинаковые для всех моделей (seed → и np.random, и раскладка UE)

mlflow_params = {
    "experiment_name": "NOISE_VALID",
    "tags": {"state": "valid", "task": "noise_robustness"},
    "note": "Валидация 7 вариантов обработки входа на одинаковых сценариях",
}

base_test_params = {
    "ue_scenario": UE_SCENARIO,
    "seeds": SEEDS,
    "deterministic": True,
    "log_info": False,
}

drone_params = {
    "direction": [1.0, 0.0, 0.0],
    "camera_name": 0,
    "progress_reward": 1.0, "target_reward": 10.0, "lateral_penalty": 0.8,
    "altitude_penalty": 0.25, "collision_fine": 6.0,
    "vx": 2.5, "vy": 2.5, "vz": 1.0,
    "max_steps": 200,
    "target_altitude": 5.0, "target_distance": 60.0,
    "angle_warmup_steps": 200, "altitude_warmup_steps": 100,
    "target_altitude_min": 1.5, "target_altitude_max": 7.0, "max_altitude": 7.0,
}

# Одна сцена, разные старт/цель. Цель = старт + direction * target_distance.
# Модели видят ТОЛЬКО картинку (CnnPolicy, без direction) — они умеют лететь вперёд по курсу камеры,
# поэтому направление во всех сценариях 0° (вдоль +X), разнообразие — за счёт точки старта и высоты.
# spawn_xy — подставь свободные точки своей карты так, чтобы на пути были разные препятствия.
UE_SEED = -1  # фиксированная раскладка сцены для ВСЕХ эпизодов (сверить смысл -1 в SpawnManager)

_S = [  # (name, spawn_xy, target_altitude)
    ("s01", (0, 0), 5.0), ("s02", (0, 10), 5.0), ("s03", (0, -10), 5.0), ("s04", (0, 20), 4.0),
    ("s05", (0, -20), 4.0), ("s06", (5, 5), 3.0), ("s07", (5, -5), 6.0), ("s08", (5, 15), 5.0),
]
SCENARIOS = [
    {"name": n, "spawn_xy": xy, "direction_deg": 0, "target_altitude": alt,
     "spawn_z_offset": 0.0, "ue_seed": UE_SEED}
    for n, xy, alt in _S
]

TERMINATION = {
    "success": "проекция смещения от старта на direction > target_distance",
    "collision": "simGetCollisionInfo().has_collided -> terminated",
    "timeout": "step_count >= max_steps -> truncated",
    "max_steps": drone_params["max_steps"],
    "target_distance_m": drone_params["target_distance"],
}

# ======================= СЕМЬ МОДЕЛЕЙ =======================
# image_shape — что отдаёт камера env; aug — цепочка обработки поверх кадра (параметры = как при обучении).
# Порядок в комбинированной — как в обучении: Gaussian -> Quantization -> Distortion.
M = r"C:\Prog\drone_drl\drone_learning\train\models"
MODELS = {
    "clean":     {"dir": rf"{M}\PPO_clear_20_03_2026__20-07-39",
                  "image_shape": (128, 128, 1), "rgb_to_depth": False, "aug": []},
    "gauss":     {"dir": rf"{M}\PPO_GaussianNoiseWrapper_14_04_2026__17-29-43",
                  "image_shape": (128, 128, 1), "rgb_to_depth": False,
                  "aug": [("GaussianNoiseWrapper", {"sigma": 0.007})]},
    "quant":     {"dir": rf"{M}\PPO_DepthQuantizationWrapper_21_04_2026__23-56-40",
                  "image_shape": (128, 128, 1), "rgb_to_depth": False,
                  "aug": [("DepthQuantizationWrapper", {"levels": 32})]},
    "radial":    {"dir": rf"{M}\PPO_DistortionWrapper_23_04_2026__22-49-29",
                  "image_shape": (128, 128, 1), "rgb_to_depth": False,
                  "aug": [("DistortionWrapper", {"strength": 0.05})]},  # СВЕРИТЬ strength
    "domainrnd": {"dir": rf"{M}\PPO_DomainRandomTest_22_04_2026__12-35-42",
                  "image_shape": (128, 128, 1), "rgb_to_depth": False, "aug": []},
    "depthany":  {"dir": rf"{M}\PPO_DepthAnythingTest_09_04_2026__17-23-07",
                  "image_shape": (128, 128, 3), "rgb_to_depth": True, "aug": []},
    # Комбинированная аугментация (21.03, на следующий день после clear). Состав и параметры — СВЕРИТЬ
    # по старому train-скрипту; ниже — дефолты обёрток.
    "combined":  {"dir": rf"{M}\PPO_aug_21_03_2026__19-11-51",
                  "image_shape": (128, 128, 1), "rgb_to_depth": False,
                  "aug": [("RandomShiftWrapper", {"pad": 6}),
                          ("SaltPepperWrapper", {"prob": 0.02}),
                          ("CutWrapper", {"max_size": 5, "max_cut_count": 2})]},
}
AUG_CLASSES = {c.__name__: c for c in (GaussianNoiseWrapper, DepthQuantizationWrapper, DistortionWrapper,
                                       RandomShiftWrapper, SaltPepperWrapper, CutWrapper)}


# ======================= ОБЁРТКИ =======================
class ImageAug(gym.ObservationWrapper):
    """Применяет к obs['image'] ровно тот же код, что старые обёртки (они рассчитаны на массив, а не Dict).
    Хранит последний кадр для предпроверки."""

    def __init__(self, env, steps):
        super().__init__(env)
        self.steps = [(AUG_CLASSES[name], SimpleNamespace(**kw)) for name, kw in steps]
        self.last_image = None

    def observation(self, obs):
        img = obs["image"] if isinstance(obs, dict) else obs
        self.last_raw = np.array(img, copy=True)
        for cls, cfg in self.steps:
            img = cls.observation(cfg, img)
        img = np.ascontiguousarray(img).astype(np.uint8)
        self.last_image = img
        if isinstance(obs, dict):
            return {**obs, "image": img}
        return img


class ObsAdapter(gym.ObservationWrapper):
    """Приводит наблюдение к observation_space модели: лишние ключи отбрасываются,
    для старых моделей без Dict отдаётся только картинка."""

    def __init__(self, env, space):
        super().__init__(env)
        self.observation_space = space

    def observation(self, obs):
        if isinstance(self.observation_space, spaces.Dict):
            return {k: obs[k] for k in self.observation_space.spaces}
        return obs["image"] if isinstance(obs, dict) else obs


# ======================= ОДНА МОДЕЛЬ =======================
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def find(env, cls):
    while env is not None:
        if isinstance(env, cls):
            return env
        env = getattr(env, "env", None)
    return None


MIN_CONTRAST = 15  # p99 - p1 в uint8: ниже — кадр «почти чёрный», глубина не различима


def frame_stats(img):
    """Статистика кадра ДО аугментаций (иначе шум маскирует пустой кадр)."""
    x = img.astype(np.float32)
    p1, p99 = np.percentile(x, [1, 99])
    s = {"shape": list(img.shape), "min": float(x.min()), "max": float(x.max()),
         "mean": float(x.mean()), "std": float(x.std()), "p1": float(p1), "p99": float(p99),
         "contrast": float(p99 - p1),
         "frac_zero": float((x <= 0).mean()), "frac_255": float((x >= 255).mean())}
    problems = []
    if s["contrast"] < MIN_CONTRAST:
        problems.append(f"низкий контраст ({s['contrast']:.0f} < {MIN_CONTRAST}): глубина не различима")
    if s["frac_zero"] > 0.9:
        problems.append("сплошной чёрный")
    if s["frac_255"] > 0.9:
        problems.append("сплошной белый")
    return s, problems


def save_preview(path, raw, proc):
    """слева — сырой кадр, по центру — он же с растянутым контрастом, справа — вход политики."""
    def cm(a):
        return cv2.applyColorMap(cv2.resize(a, (256, 256), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)
    r = raw[..., 0]
    stretched = cv2.normalize(r, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imwrite(path, np.hstack([cm(r), cm(stretched), cm(proc[..., 0])]))


def preflight(tester, model):
    """Для КАЖДОГО сценария: сброс, проверка кадра и один шаг с нулевым действием (столкновение на спавне)."""
    model_img_space = (model.observation_space["image"]
                       if isinstance(model.observation_space, spaces.Dict) else model.observation_space)
    aug = find(tester.env, ImageAug)
    report, ok = {"model_expects": list(model_img_space.shape), "scenarios": {}}, True
    pdir = Path(tester.out_dir) / "preflight"
    pdir.mkdir(exist_ok=True)

    for sc in SCENARIOS:
        np.random.seed(SEEDS[0])
        opts = {k: v for k, v in sc.items() if k != "name"}
        obs, _ = tester.env.reset(seed=SEEDS[0], options=opts)
        stats, problems = frame_stats(aug.last_raw)

        img = aug.last_image
        chw = (img.shape[2], img.shape[0], img.shape[1])
        if chw != tuple(model_img_space.shape) and tuple(img.shape) != tuple(model_img_space.shape):
            problems.append(f"форма {img.shape} != {model_img_space.shape}")
        try:
            model.predict(obs, deterministic=True)
        except Exception as e:
            problems.append(f"predict: {e}")

        _, _, term, _, info = tester.env.step(np.zeros(3, dtype=np.float32))
        if term and info.get("collision"):
            obj = info.get("episode_summary", {}).get("collision_object", "")
            problems.append(f"столкновение на спавне ({obj}) — сменить spawn_xy")

        save_preview(str(pdir / f"{sc['name']}.png"), aug.last_raw, img)
        stats["problems"] = problems
        report["scenarios"][sc["name"]] = stats
        ok &= not problems
        print(f"  {sc['name']}: contrast={stats['contrast']:.0f} mean={stats['mean']:.0f} {problems}", flush=True)

    report["ok"] = bool(ok)
    with open(f"{tester.out_dir}/preflight.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def run_one(name, group, check_only=False):
    cfg = MODELS[name]
    ckpt = str(Path(cfg["dir"]) / CKPT_NAME)
    run_name = f"{group}/{name}"
    setup_logger(f"{group}_{name}")

    test_params = {**base_test_params, "checkpoint_path": ckpt, "image_shape": cfg["image_shape"],
                   "model": name}
    model = PPO.load(ckpt, device="cuda")

    wrappers = []
    if cfg["rgb_to_depth"]:
        wrappers.append((RgbToDepthWrapper, {"encoder": "vits", "output_size": (128, 128)}))
    wrappers.append((ImageAug, {"steps": cfg["aug"]}))
    wrappers.append((ObsAdapter, {"space": model.observation_space}))

    mlp = {**mlflow_params, "tags": {**mlflow_params["tags"], "model": name, "group": group}}
    tester = DroneTestBase(run_name, mlp, test_params, drone_params, wrappers=wrappers, log=True)
    Path(tester.out_dir).mkdir(parents=True, exist_ok=True)
    tester.make_env(ENV_ID)
    tester.model = model

    print(f"[preflight] {name}", flush=True)
    stats = preflight(tester, model)
    print(f"[preflight] {name}: ok={stats['ok']}", flush=True)
    if not stats["ok"]:
        sys.exit(2)
    if check_only:
        return

    tester.run(SCENARIOS)


# ======================= ВСЕ МОДЕЛИ + СВОДКА =======================
def merge(group):
    root = Path("tests") / group
    rows = []
    for name in MODELS:
        ep_f, st_f = root / name / "episodes.csv", root / name / "steps.csv"
        if not ep_f.exists():
            continue
        ep, st = pd.read_csv(ep_f), pd.read_csv(st_f)
        st = st.sort_values(["episode_id", "step"])
        d = st.groupby("episode_id")[["x", "y", "z"]].diff()
        st["seg"] = np.sqrt((d ** 2).sum(axis=1))
        agg = st.groupby("episode_id").agg(total_reward=("reward", "sum"), path_length_m=("seg", "sum"))
        ep = ep.merge(agg, on="episode_id", how="left")
        ep.insert(0, "model", name)
        rows.append(ep)
    if not rows:
        print(f"Ни одна модель не прошла предпроверку — см. tests/{group}/*/preflight.json")
        return
    df = pd.concat(rows, ignore_index=True)
    first = ["model", "scenario", "seed", "success", "collision", "reason", "steps",
             "total_reward", "path_length_m"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(root / "episodes.csv", index=False)

    config = {
        "date": datetime.now().isoformat(),
        "env_id": ENV_ID, "ue_scenario": UE_SCENARIO, "seeds": SEEDS,
        "deterministic": True, "checkpoint_type": CKPT_NAME,
        "drone_params": drone_params, "scenarios": SCENARIOS, "termination": TERMINATION,
        "models": {},
    }
    for name, cfg in MODELS.items():
        ckpt = Path(cfg["dir"]) / CKPT_NAME
        pf = root / name / "preflight.json"
        config["models"][name] = {
            "checkpoint": str(ckpt),
            "checkpoint_sha256": sha256(ckpt) if ckpt.exists() else None,
            "camera_image_shape": cfg["image_shape"],
            "rgb_to_depth": {"encoder": "vits", "output_size": [128, 128]} if cfg["rgb_to_depth"] else None,
            "augmentations": cfg["aug"],
            "preflight": json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else None,
        }
    (root / "eval_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(df.groupby("model")[["success", "collision", "steps", "total_reward", "path_length_m"]].mean().round(3))
    print(f"Готово: {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--check", action="store_true",
                    help="только предпроверка сценариев (на модели clean или --model), без прогонов")
    ap.add_argument("--group", default=f"noise_valid_{UE_SCENARIO}_{datetime.now():%d_%m_%Y__%H-%M}")
    args = ap.parse_args()

    if args.check:
        run_one(args.model or "clean", args.group + "_check", check_only=True)
    elif args.model:
        run_one(args.model, args.group)
    else:
        for name in MODELS:
            code = subprocess.call([sys.executable, __file__, "--model", name, "--group", args.group])
            if code != 0:
                print(f"!! {name}: код {code}, см. tests/{args.group}/{name}/preflight.*", flush=True)
        merge(args.group)
