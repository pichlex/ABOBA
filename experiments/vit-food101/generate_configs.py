import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _config_generator import abm_label, common_parser, experiment_name, pairs, write_plan


def main() -> None:
    parser = common_parser("Generate ViT Food101 configs.")
    parser.add_argument("--sgd-epochs", type=int, default=25)
    parser.add_argument("--adamw-epochs", type=int, default=40)
    parser.add_argument("--sgd-abm", type=float, nargs="+", default=[2.0])
    parser.add_argument("--adamw-abm", type=float, nargs="+", default=[1.0])
    parser.add_argument("--sgd-batch-sizes", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--adamw-batch-sizes", type=int, nargs="+", default=[64, 128, 256])
    args = parser.parse_args()
    plan = []
    for optimizer, epochs, lr, weight_decay, eta_min, abms, batch_sizes in (
        ("sgd", args.sgd_epochs, 0.005, 0.005, 0.001, args.sgd_abm, args.sgd_batch_sizes),
        ("adamw", args.adamw_epochs, 0.001, 0.005, 0.00001, args.adamw_abm, args.adamw_batch_sizes),
    ):
        for seed, batch_size in pairs(args.seeds, batch_sizes):
            cfg = {
                "experiment_type": "vit",
                "dataset": "food101",
                "optimizer": optimizer,
                "batch_size": batch_size,
                "epochs": epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "scheduler": "cosine",
                "scheduler_T_max": epochs,
                "scheduler_eta_min": eta_min,
                "image_size": 224,
                "adaptive_batch_min": 8,
                "adaptive_batch_max": 4096,
                "lora_r": 8,
                "lora_alpha": 16,
                "lora_dropout": 0.1,
                "lora_target_modules": ["qkv"],
                "pretrained": True,
                "model_path": "models/faster_vit_0.pth.tar",
                "adaptive_batch": False,
                "seed": seed,
                "report_to": args.report_to,
                "mlflow_experiment": experiment_name("vit-food101", optimizer, "food101", "basic", batch_size, seed),
            }
            plan.append((args.output_root / optimizer / "food101" / "basic" / f"bs{batch_size}-seed{seed}.json", cfg))
        for abm in abms:
            strategy = "aboba-adamw" if optimizer == "adamw" else "aboba-sgd"
            for seed, batch_size in pairs(args.seeds, batch_sizes):
                cfg = {
                    "experiment_type": "vit",
                    "dataset": "food101",
                    "optimizer": optimizer,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "scheduler": "cosine",
                    "scheduler_T_max": epochs,
                    "scheduler_eta_min": eta_min,
                    "image_size": 224,
                    "adaptive_batch_min": 8,
                    "adaptive_batch_max": 4096,
                    "lora_r": 8,
                    "lora_alpha": 16,
                    "lora_dropout": 0.1,
                    "lora_target_modules": ["qkv"],
                    "pretrained": True,
                    "model_path": "models/faster_vit_0.pth.tar",
                    "adaptive_batch": True,
                    "adaptive_batch_strategy": strategy,
                    "batch_size_multiplier": abm,
                    "epoch_start_ab": 2,
                    "seed": seed,
                    "report_to": args.report_to,
                    "mlflow_experiment": experiment_name("vit-food101", optimizer, "food101", strategy, batch_size, seed, abm),
                }
                plan.append((args.output_root / optimizer / "food101" / strategy / abm_label(abm) / f"bs{batch_size}-seed{seed}.json", cfg))
    write_plan(plan, args.dry_run, args.overwrite)


if __name__ == "__main__":
    main()
