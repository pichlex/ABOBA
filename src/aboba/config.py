import json
from pathlib import Path
from typing import Any, Dict


ALLOWED_STRATEGIES = frozenset(
    {
        "aboba-sgd",
        "aboba-sgd-iter",
        "aboba-adamw",
        "seesaw",
        "cabs",
    }
)

DEFAULTS: Dict[str, Any] = {
    "experiment_type": "resnet",
    "dataset": "cifar10",
    "model": "resnet18",
    "batch_size": 64,
    "epochs": 20,
    "optimizer": "sgd",
    "lr": 0.1,
    "momentum": 0.9,
    "nesterov": False,
    "weight_decay": 5e-4,
    "adaptive_batch": False,
    "adaptive_batch_strategy": "aboba-sgd",
    "batch_size_multiplier": 1.0,
    "adaptive_batch_min": 10,
    "adaptive_batch_max": 65536,
    "epoch_start_ab": 2,
    "augment": True,
    "num_workers": 2,
    "seed": 42,
    "mlflow_experiment": "aboba",
    "report_to": "mlflow",
    "scheduler": None,
    "scheduler_step_unit": "epoch",
    "scheduler_milestones": [30, 60],
    "scheduler_gamma": 0.1,
    "max_train_steps": None,
    "preprocessing": "default",
    "cabs_running_avg_constant": 0.95,
    "cabs_eps": 0.0,
    "cabs_c": 1.0,
}


VIT_DEFAULTS: Dict[str, Any] = {
    **DEFAULTS,
    "experiment_type": "vit",
    "dataset": "food101",
    "model_name": "faster_vit_0_224",
    "pretrained": True,
    "model_path": "models/faster_vit_0.pth.tar",
    "batch_size": 32,
    "optimizer": "adamw",
    "lr": 3e-4,
    "weight_decay": 0.01,
    "adaptive_batch_min": 8,
    "adaptive_batch_max": 512,
    "epoch_start_ab": 1,
    "scheduler": "cosine",
    "scheduler_T_max": 20,
    "scheduler_eta_min": 5e-6,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "lora_target_modules": ["qkv"],
    "val_split": 0.2,
    "image_size": 224,
    "data_dir": "../datasets",
    "download": True,
}


def validate_config(config: Dict[str, Any]) -> Dict[str, Any]:
    strategy = str(config.get("adaptive_batch_strategy", "aboba-sgd")).lower()
    if bool(config.get("adaptive_batch", False)) and strategy not in ALLOWED_STRATEGIES:
        allowed = ", ".join(sorted(ALLOWED_STRATEGIES))
        raise ValueError(
            f"Unsupported adaptive_batch_strategy {strategy!r}. Allowed values: {allowed}."
        )
    config["adaptive_batch_strategy"] = strategy
    return config


def load_config(path: str | Path) -> Dict[str, Any]:
    config_path = Path(path)
    with config_path.open() as f:
        raw = json.load(f)
    experiment_type = str(raw.get("experiment_type", "resnet")).lower()
    defaults = VIT_DEFAULTS if experiment_type == "vit" else DEFAULTS
    merged = {**defaults, **raw}
    return validate_config(merged)
