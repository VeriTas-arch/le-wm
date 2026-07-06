import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "datasets" / ".cache" / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "datasets" / ".cache" / "matplotlib"))

import torch
from torch import nn
from transformers import ViTConfig, ViTModel

from jepa import JEPA
from module import ARPredictor, Embedder, MLP


def vit_hf(
    size: str = "tiny",
    patch_size: int = 16,
    image_size: int = 224,
    pretrained: bool = False,
    use_mask_token: bool = False,
) -> nn.Module:
    if pretrained:
        raise ValueError("LeWM HF configs use pretrained=False; pretrained=True is unsupported here.")

    size_configs = {
        "tiny": {"hidden_size": 192, "num_hidden_layers": 12, "num_attention_heads": 3},
        "small": {"hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6},
        "base": {"hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12},
        "large": {"hidden_size": 1024, "num_hidden_layers": 24, "num_attention_heads": 16},
        "huge": {"hidden_size": 1280, "num_hidden_layers": 32, "num_attention_heads": 16},
    }
    cfg = dict(size_configs[size])
    cfg["intermediate_size"] = cfg["hidden_size"] * 4
    cfg["image_size"] = image_size
    cfg["patch_size"] = patch_size
    config = ViTConfig(**cfg)
    model = ViTModel(config, add_pooling_layer=False, use_mask_token=use_mask_token)
    model.config.interpolate_pos_encoding = True
    return model


def build_model(config_path: Path) -> JEPA:
    cfg = json.loads(config_path.read_text())

    encoder_cfg = cfg["encoder"]
    encoder = vit_hf(
        encoder_cfg["size"],
        patch_size=encoder_cfg["patch_size"],
        image_size=encoder_cfg["image_size"],
        pretrained=False,
        use_mask_token=False,
    )

    def mlp(name: str) -> MLP:
        mlp_cfg = cfg[name]
        return MLP(
            input_dim=mlp_cfg["input_dim"],
            output_dim=mlp_cfg["output_dim"],
            hidden_dim=mlp_cfg["hidden_dim"],
            norm_fn=torch.nn.BatchNorm1d,
        )

    return JEPA(
        encoder=encoder,
        predictor=ARPredictor(**strip_target(cfg["predictor"])),
        action_encoder=Embedder(**strip_target(cfg["action_encoder"])),
        projector=mlp("projector"),
        pred_proj=mlp("pred_proj"),
    )


def strip_target(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "_target_"}


def remap_transformers_vit_keys(state_dict: dict) -> dict:
    remapped = {}
    replacements = {
        ".attention.attention.query.": ".attention.q_proj.",
        ".attention.attention.key.": ".attention.k_proj.",
        ".attention.attention.value.": ".attention.v_proj.",
        ".attention.output.dense.": ".attention.o_proj.",
        ".intermediate.dense.": ".mlp.fc1.",
        ".output.dense.": ".mlp.fc2.",
    }

    for key, value in state_dict.items():
        new_key = key
        if new_key.startswith("encoder.encoder.layer."):
            new_key = new_key.replace("encoder.encoder.layer.", "encoder.layers.", 1)
            for old, new in replacements.items():
                new_key = new_key.replace(old, new)
        remapped[new_key] = value
    return remapped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()

    state_dict = torch.load(args.src / "weights.pt", map_location="cpu", weights_only=False)
    state_dict = remap_transformers_vit_keys(state_dict)

    if args.out is not None:
        model = build_model(args.src / "config.json")
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model, args.out)
        print(args.out)

    if args.checkpoint_dir is not None:
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.src / "config.json", args.checkpoint_dir / "config.json")
        torch.save(state_dict, args.checkpoint_dir / "weights.pt")
        print(args.checkpoint_dir)


if __name__ == "__main__":
    main()
