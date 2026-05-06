import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _config_generator import abm_label, common_parser, experiment_name, pairs, write_plan


def main() -> None:
    parser = common_parser("Generate ResNet CIFAR-10 configs.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--sgd-abm", type=float, nargs="+", default=[2.0])
    parser.add_argument("--adamw-abm", type=float, nargs="+", default=[0.02])
    parser.add_argument("--basic-batch-sizes", type=int, nargs="+", default=[128, 256, 512])
    parser.add_argument("--adaptive-batch-sizes", type=int, nargs="+", default=[128, 256, 512])
    args = parser.parse_args()
    plan = []
    for optimizer, lr, weight_decay, abms in (
        ("sgd", 0.01, 5e-4, args.sgd_abm),
        ("adamw", 5e-4, 5e-4, args.adamw_abm),
    ):
        for seed, batch_size in pairs(args.seeds, args.basic_batch_sizes):
            cfg = {
                "experiment_type": "resnet",
                "dataset": "cifar10",
                "model": "resnet18",
                "optimizer": optimizer,
                "batch_size": batch_size,
                "epochs": args.epochs,
                "lr": lr,
                "weight_decay": weight_decay,
                "scheduler": "cosine",
                "scheduler_T_max": args.epochs,
                "scheduler_eta_min": 1e-6,
                "adaptive_batch": False,
                "seed": seed,
                "report_to": args.report_to,
                "mlflow_experiment": experiment_name("resnet-cifar10", optimizer, "cifar10", "basic", batch_size, seed),
            }
            plan.append((args.output_root / optimizer / "cifar10" / "basic" / f"bs{batch_size}-seed{seed}.json", cfg))
        for abm in abms:
            strategy = "aboba-adamw" if optimizer == "adamw" else "aboba-sgd-iter"
            for seed, batch_size in pairs(args.seeds, args.adaptive_batch_sizes):
                cfg = {
                    "experiment_type": "resnet",
                    "dataset": "cifar10",
                    "model": "resnet18",
                    "optimizer": optimizer,
                    "batch_size": batch_size,
                    "epochs": args.epochs,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "scheduler": "cosine",
                    "scheduler_T_max": args.epochs,
                    "scheduler_eta_min": 1e-6,
                    "adaptive_batch": True,
                    "adaptive_batch_strategy": strategy,
                    "batch_size_multiplier": abm,
                    "epoch_start_ab": 2,
                    "seed": seed,
                    "report_to": args.report_to,
                    "mlflow_experiment": experiment_name("resnet-cifar10", optimizer, "cifar10", strategy, batch_size, seed, abm),
                }
                plan.append((args.output_root / optimizer / "cifar10" / strategy / abm_label(abm) / f"bs{batch_size}-seed{seed}.json", cfg))
    write_plan(plan, args.dry_run, args.overwrite)


if __name__ == "__main__":
    main()
