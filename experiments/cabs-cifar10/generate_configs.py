import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _config_generator import common_parser, experiment_name, pairs, write_plan


def main() -> None:
    parser = common_parser("Generate CABS CIFAR-10 reference configs.")
    parser.add_argument("--epochs", type=int, default=10000000)
    parser.add_argument("--adaptive-batch-sizes", type=int, nargs="+", default=[16])
    parser.add_argument("--basic-batch-sizes", type=int, nargs="+", default=[64])
    args = parser.parse_args()
    plan = []
    for variant in ("basic", "cabs", "seesaw", "aboba-sgd-iter"):
        batch_sizes = args.basic_batch_sizes if variant == "basic" else args.adaptive_batch_sizes
        for seed, batch_size in pairs(args.seeds[:1], batch_sizes):
            cfg = {
                "experiment_type": "resnet",
                "dataset": "cifar10",
                "model": "cabs_2conv_3dense",
                "preprocessing": "cabs_reference",
                "optimizer": "sgd",
                "batch_size": batch_size,
                "epochs": args.epochs,
                "lr": 0.1,
                "momentum": 0.0,
                "nesterov": False,
                "weight_decay": 0.0005,
                "scheduler": "cosine",
                "scheduler_step_unit": "examples",
                "scheduler_eta_min": 0.001,
                "scheduler_T_max_examples": 10000000,
                "max_examples_accessed": 10000000,
                "adaptive_batch_min": 16,
                "adaptive_batch_max": 2048,
                "epoch_start_ab": 1,
                "adaptive_batch": variant != "basic",
                "seed": seed,
                "report_to": args.report_to,
                "mlflow_experiment": experiment_name("cabs-cifar10", "sgd", "cifar10", variant, batch_size, seed),
            }
            if variant != "basic":
                cfg["adaptive_batch_strategy"] = variant
            if variant == "cabs":
                cfg.update(
                    {
                        "cabs_running_avg_constant": 0.95,
                        "cabs_eps": 0.0,
                        "cabs_c": 1.0,
                        "cabs_batch_lr": 0.1,
                    }
                )
            plan.append((args.output_root / "sgd" / "cifar10" / variant / f"bs{batch_size}-seed{seed}.json", cfg))
    write_plan(plan, args.dry_run, args.overwrite)


if __name__ == "__main__":
    main()
