# 🅰️🅱️🅾️🅱️🅰️

Experiments for the paper ```ABOBA: Adaptive Batch Optimization Based Approach```.

## Layout

- `src/aboba`: training, data, optimizer, config, and adaptive batch logic.
- `experiments/resnet-cifar100`: ResNet CIFAR-100 config generator and example.
- `experiments/resnet-cifar10`: ResNet CIFAR-10 config generator and example.
- `experiments/cabs-cifar10`: CABS reference setup generator and example.
- `experiments/vit-food101`: ViT Food101 config generator and example.
- `experiments/variance-stability`: variance stability experiments.

## Strategies

Supported `adaptive_batch_strategy` values:

- `aboba-sgd`
- `aboba-sgd-iter`
- `aboba-adamw`
- `seesaw`
- `cabs`

Fixed-batch runs use `"adaptive_batch": false` and are generated under the
`basic` variant.

## Hyperparameters

The table lists the settings used by the paper-figure plotting notebooks.
Generators default to these settings, and wider sweeps can be requested with
their CLI arguments.

The project is MLflow-friendly: generated configs include `report_to: "mlflow"`
and stable `mlflow_experiment` names for filtering and aggregation.

| Figure set | Experiment | Model | Optimizer | Strategy | Initial batch sizes | Adaptive batch multiplier | Epoch/budget | LR | Weight decay | Scheduler |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Figure 1 | `resnet-cifar10` | ResNet-18 | SGD | `aboba-sgd-iter` | `128, 256, 512` | `2` | `200` epochs | `0.01` | `0.0005` | cosine, `T_max=200`, `eta_min=0.000001` |
| Figures 2, 4a | `resnet-cifar100` | ResNet-34 | SGD | `aboba-sgd` | `16, 64, 256` | `4` | `40` epochs | `0.005` | `0.005` | cosine, `T_max=40`, `eta_min=0.0001` |
| Figures 3, 4b | `vit-food101` | FasterViT + LoRA | SGD | `aboba-sgd` | `16, 64, 256` | `2` | `25` epochs | `0.005` | `0.005` | cosine, `T_max=25`, `eta_min=0.001` |
| Figures 5, 7a | `resnet-cifar100` | ResNet-34 | AdamW | `aboba-adamw` | `64, 128, 256` | `0.02` | `40` epochs | `0.0001` | `0.005` | cosine, `T_max=40`, `eta_min=0.00001` |
| Figures 6, 7b | `vit-food101` | FasterViT + LoRA | AdamW | `aboba-adamw` | `64, 128, 256` | `1` | `40` epochs | `0.001` | `0.005` | cosine, `T_max=40`, `eta_min=0.00001` |
| Reference | `cabs-cifar10` | 2-conv/3-dense reference net | SGD | `cabs`, `aboba-sgd-iter` | basic: `64`; adaptive: `16` | `1` | `10,000,000` samples | `0.1` | `0.0005` | cosine by examples, `eta_min=0.001` |

Shared defaults: seeds `1, 2, 3`, augmentation enabled, and SeeSaw `alpha=3`
except the ResNet CIFAR-10 and CABS reference sweeps, which use `alpha=2`.

## Usage

```bash
uv sync
uv run aboba-train --config experiments/resnet-cifar100/example.json
```

Generate configs without writing files:

```bash
uv run python experiments/resnet-cifar100/generate_configs.py --dry-run
uv run python experiments/resnet-cifar10/generate_configs.py --dry-run
uv run python experiments/cabs-cifar10/generate_configs.py --dry-run
uv run python experiments/vit-food101/generate_configs.py --dry-run
```
