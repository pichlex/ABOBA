import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _config_generator import abm_label, common_parser, experiment_name, pairs, write_plan


def main() -> None:
    parser = common_parser("Generate ResNet CIFAR-100 configs.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--sgd-abm", type=float, nargs="+", default=[4.0])
    parser.add_argument("--adamw-abm", type=float, nargs="+", default=[0.02])
    parser.add_argument("--sgd-batch-sizes", type=int, nargs="+", default=[16, 64, 256])
    parser.add_argument("--adamw-batch-sizes", type=int, nargs="+", default=[64, 128, 256])
    args = parser.parse_args()

    plan = []
    for optimizer, lr, weight_decay, eta_min, abms, batch_sizes in (
        ("sgd", 0.005, 0.005, 0.0001, args.sgd_abm, args.sgd_batch_sizes),
        ("adamw", 0.0001, 0.005, 0.00001, args.adamw_abm, args.adamw_batch_sizes),
    ):
        for seed, batch_size in pairs(args.seeds, batch_sizes):
            cfg = {
                "experiment_type": "resnet",
                "dataset": "cifar100",
                "model": "resnet34",
                "optimizer": optimizer,
                "batch_size": batch_size,
                "epochs": args.epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "scheduler": "cosine",
                "scheduler_T_max": args.epochs,
                "scheduler_eta_min": eta_min,
                "adaptive_batch": False,
                "seed": seed,
                "report_to": args.report_to,
                "mlflow_experiment": experiment_name("resnet-cifar100", optimizer, "cifar100", "basic", batch_size, seed),
            }
            plan.append((args.output_root / optimizer / "cifar100" / "basic" / f"bs{batch_size}-seed{seed}.json", cfg))
        for abm in abms:
            strategy = "aboba-adamw" if optimizer == "adamw" else "aboba-sgd"
            for seed, batch_size in pairs(args.seeds, batch_sizes):
                cfg = {
                    "experiment_type": "resnet",
                    "dataset": "cifar100",
                    "model": "resnet34",
                    "optimizer": optimizer,
                    "batch_size": batch_size,
                    "epochs": args.epochs,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "scheduler": "cosine",
                    "scheduler_T_max": args.epochs,
                    "scheduler_eta_min": eta_min,
                    "adaptive_batch": True,
                    "adaptive_batch_strategy": strategy,
                    "batch_size_multiplier": abm,
                    "adaptive_batch_min": 10,
                    "adaptive_batch_max": 4096,
                    "epoch_start_ab": 2,
                    "seed": seed,
                    "report_to": args.report_to,
                    "mlflow_experiment": experiment_name("resnet-cifar100", optimizer, "cifar100", strategy, batch_size, seed, abm),
                }
                plan.append((args.output_root / optimizer / "cifar100" / strategy / abm_label(abm) / f"bs{batch_size}-seed{seed}.json", cfg))
    write_plan(plan, args.dry_run, args.overwrite)


if __name__ == "__main__":
    main()
