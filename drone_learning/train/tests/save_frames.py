"""
Кадры со всеми вариантами обработки входа на одной карте. Без моделей, полётов и метрик.

Один процесс, один reset на сценарий. С ОДНОЙ позы дрона берутся:
  - кадр глубины AirSim -> к нему применяются все цепочки аугментаций (clean, gauss, quant, radial, combined);
  - RGB-кадр с той же камеры -> из него Depth Anything строит depthany.
Так весь ряд в сетке — одна и та же сцена, отличается только обработка.

    python aug_frames.py
    python aug_frames.py --upload --out frames_aug/<папка>   # только залить в MLflow

Результат: frames_aug/<папка>/
    <scenario>_<variant>.png   — по одному файлу на вариант
    <scenario>_grid.png        — все варианты в один ряд с подписями
"""
import argparse
import os
from datetime import datetime
from pathlib import Path

try:
    import sim.cosysairsim as airsim   # клиент Cosys-AirSim
except ImportError:
    import airsim
import cv2
import numpy as np
import gymnasium as gym
from gymnasium import spaces

import drone_test_noice as V
from drone_learning.train.tests.drone_test_base import DroneTestBase
from drone_learning.wrappers.augmentation_obs import RgbToDepthWrapper

SCEN = ["s01", "s04", "s06"]   # сценарии (= точки старта) для съёмки
UPSCALE = 4                    # 128 -> 512, nearest
IMG_SIZE = (128, 128)          # размер, в котором кадры шли на вход при обучении
COLORMAP = None                # None = серый; или cv2.COLORMAP_VIRIDIS / cv2.COLORMAP_INFERNO

USE_REMOTE_MLFLOW = True
ML_FLOW_TRACKING_URI = "http://192.168.88.115:5000" if USE_REMOTE_MLFLOW else None
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://192.168.88.115:9000"
os.environ["AWS_ACCESS_KEY_ID"] = "mlflow"
os.environ["AWS_SECRET_ACCESS_KEY"] = "mlflowflow"

# Уникальные цепочки обработки. domainrnd опущен: это рандомизация сцены при обучении, кадр = clean.
VARIANTS = {n: V.MODELS[n]["aug"] for n in ("clean", "gauss", "quant", "radial", "combined")}
GRID_ORDER = ["rgb", *VARIANTS, "depthany"]


# ======================= отрисовка =======================
def stretch_range(img, lo_p=1, hi_p=99):
    """Диапазон для растяжки контраста (перцентили, чтобы выбросы не съедали шкалу)."""
    lo, hi = np.percentile(np.asarray(img, np.float32), [lo_p, hi_p])
    return float(lo), float(max(hi, lo + 1))


def to_png(img, rng=None):
    """rng=(lo, hi): линейно растягивает [lo, hi] -> [0, 255]. Только для просмотра, на вход сети не влияет.
    3-канальный вход считается RGB."""
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    a = np.ascontiguousarray(a)
    if rng is not None and a.ndim == 2:
        lo, hi = rng
        a = np.clip((a.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255)
    a = a.astype(np.uint8)
    if a.ndim == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    elif COLORMAP is not None:
        a = cv2.applyColorMap(a, COLORMAP)
    return cv2.resize(a, (a.shape[1] * UPSCALE, a.shape[0] * UPSCALE), interpolation=cv2.INTER_NEAREST)


def apply_chain(img, steps):
    for name, kw in steps:
        img = V.AUG_CLASSES[name].observation(V.SimpleNamespace(**kw), img)
    return np.ascontiguousarray(img).astype(np.uint8)


# ======================= среда и съёмка =======================
def make_env():
    V.setup_logger("aug_frames")
    test_params = {**V.base_test_params, "image_shape": (*IMG_SIZE, 1), "model": "aug_frames",
                   "checkpoint_path": str(Path(V.MODELS["clean"]["dir"]) / V.CKPT_NAME)}
    tester = DroneTestBase("aug_frames", V.mlflow_params, test_params, V.drone_params,
                           wrappers=[(V.ImageAug, {"steps": []})], log=False)
    tester.make_env(V.ENV_ID)
    return tester.env


class _DummyRgbEnv(gym.Env):
    """Пустышка под RgbToDepthWrapper: чтобы обёртка не трогала живой env (камеру/формат кадра)."""
    def __init__(self):
        self.observation_space = spaces.Dict({"image": spaces.Box(0, 255, (*IMG_SIZE, 3), np.uint8)})
        self.action_space = spaces.Box(-1, 1, (3,), np.float32)


def make_depth_anything(env=None):
    """Модель DA из той же обёртки, что при обучении; вызывается напрямую на RGB-кадре."""
    return RgbToDepthWrapper(_DummyRgbEnv(), encoder="vits", output_size=IMG_SIZE)


def report(name, img):
    a = np.asarray(img, np.float32)
    print(f"  {name}: shape={a.shape} min={a.min():.1f} max={a.max():.1f} "
          f"mean={a.mean():.1f} unique={len(np.unique(a))}", flush=True)


def run_depth_anything(da, rgb):
    obs = {"image": rgb}
    try:
        out = da.observation(obs)
    except (TypeError, KeyError, IndexError):  # обёртка ждёт массив, а не Dict
        out = da.observation(rgb)
    return out["image"] if isinstance(out, dict) else out


def grab_rgb(env):
    """RGB с той же камеры и той же позы, что кадр глубины. Возвращает RGB uint8 размера IMG_SIZE."""
    client = env.unwrapped.client
    req = airsim.ImageRequest(V.drone_params["camera_name"], airsim.ImageType.Scene, False, False)
    r = client.simGetImages([req])[0]
    buf = np.frombuffer(r.image_data_uint8, np.uint8)
    ch = buf.size // (r.height * r.width)               # 3 или 4 канала — зависит от версии AirSim
    bgr = buf.reshape(r.height, r.width, ch)[..., :3]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, IMG_SIZE, interpolation=cv2.INTER_AREA)


def safe_close(env):
    try:
        env.close()
    except NotImplementedError:  # AirSimEnv.close не реализован
        pass


def capture(out):
    env = make_env()
    aug = V.find(env, V.ImageAug)
    da = make_depth_anything(env)

    for sc in V.SCENARIOS:
        if sc["name"] not in SCEN:
            continue
        np.random.seed(V.SEEDS[0])
        opts = {k: v for k, v in sc.items() if k != "name"}
        env.reset(seed=V.SEEDS[0], options=opts)

        depth = aug.last_raw          # кадр глубины после reset
        rgb = grab_rgb(env)           # RGB с той же позы, дрон между запросами не двигался
        report("depth", depth)
        report("rgb", rgb)

        rng = stretch_range(depth)    # одна шкала для всех вариантов глубины
        for name, steps in VARIANTS.items():
            np.random.seed(0)         # одинаковый шум между запусками
            cv2.imwrite(str(out / f"{sc['name']}_{name}.png"), to_png(apply_chain(depth.copy(), steps), rng))

        da_depth = run_depth_anything(da, rgb)
        cv2.imwrite(str(out / f"{sc['name']}_rgb.png"), to_png(rgb))
        cv2.imwrite(str(out / f"{sc['name']}_depthany.png"), to_png(da_depth, stretch_range(da_depth)))
        print(f"[capture] {sc['name']} готов", flush=True)

    safe_close(env)


def make_grids(out):
    for sc in SCEN:
        tiles = []
        for n in GRID_ORDER:
            img = cv2.imread(str(out / f"{sc}_{n}.png"))
            if img is None:
                continue
            img = img.copy()
            cv2.putText(img, n, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            tiles.append(img)
        if tiles:
            cv2.imwrite(str(out / f"{sc}_grid.png"), np.hstack(tiles))
    print(f"Готово: {out}")


def log_to_mlflow(out):
    """Сетки -> grids/, отдельные кадры -> frames/."""
    import mlflow
    if ML_FLOW_TRACKING_URI:
        mlflow.set_tracking_uri(ML_FLOW_TRACKING_URI)
    mlflow.set_experiment(V.mlflow_params["experiment_name"])
    with mlflow.start_run(run_name=f"aug_frames/{out.name}"):
        mlflow.set_tags({**V.mlflow_params["tags"], "task": "aug_frames", "state": "visual"})
        mlflow.log_params({"ue_scenario": V.UE_SCENARIO, "scenarios": ",".join(SCEN),
                           "variants": ",".join(GRID_ORDER)})
        mlflow.log_dict({n: V.MODELS[n]["aug"] for n in VARIANTS}, "augmentations.json")
        for p in sorted(out.glob("*.png")):
            mlflow.log_artifact(str(p), "grids" if p.stem.endswith("_grid") else "frames")
        print(f"MLflow: {mlflow.get_tracking_uri()} run_id={mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true", help="только загрузить существующую папку --out в MLflow")
    ap.add_argument("--no-mlflow", action="store_true", help="не загружать в MLflow после съёмки")
    ap.add_argument("--out", default=f"frames_aug/{V.UE_SCENARIO}_{datetime.now():%d_%m_%Y__%H-%M}")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.upload:
        log_to_mlflow(out)
    else:
        capture(out)
        make_grids(out)
        if not args.no_mlflow:
            log_to_mlflow(out)