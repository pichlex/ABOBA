import argparse

from .config import load_config
from .data import get_dataloaders
from .train import train_model
from .vit.data import get_dataloaders as get_vit_dataloaders
from .vit.train import train_model as train_vit_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ABOBA experiments.")
    parser.add_argument("--config", required=True, help="Path to a JSON config.")
    args = parser.parse_args()

    config = load_config(args.config)
    experiment_type = str(config.get("experiment_type", "resnet")).lower()
    if experiment_type == "vit":
        train_loader, val_loader, test_loader, num_classes = get_vit_dataloaders(config)
        result = train_vit_model(config, train_loader, val_loader, test_loader, num_classes)
    else:
        train_loader, val_loader, test_loader = get_dataloaders(config)
        result = train_model(config, train_loader, val_loader, test_loader)
    print("Training finished. Best metrics:", result["best_test"])


if __name__ == "__main__":
    main()
