from .bdh import BDH, BDHConfig
from .transformer import Transformer, TransformerConfig


def build_model(model_cfg: dict, vocab_size: int):
    cfg = dict(model_cfg)
    arch = cfg.pop("arch")
    cfg["vocab_size"] = vocab_size
    if arch == "bdh":
        return BDH(BDHConfig(**cfg))
    if arch == "transformer":
        return Transformer(TransformerConfig(attention="softmax", **cfg))
    if arch == "linear_attention":
        return Transformer(TransformerConfig(attention="linear", **cfg))
    raise ValueError(f"unknown arch {arch}")
