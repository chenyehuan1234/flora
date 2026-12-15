"""Model recipes. Keep heavy dependencies inside functions: snapshots run in the API."""

from __future__ import annotations

import re
from pathlib import Path


def catalog(provider, query):
    from .scaffold import NATIVE

    if provider == "native":
        models = list(NATIVE)
    elif provider == "torchvision":
        import torchvision.models as tv

        models = tv.list_models(module=tv)
    elif provider == "timm":
        import timm

        models = timm.list_models()
    elif provider == "transformers":
        if query.startswith("hub:"):
            from huggingface_hub import HfApi

            # Online search is opt-in; never send a private token on discovery.
            models = [
                m.id
                for m in HfApi(token=False).list_models(
                    search=query[4:].strip(), filter="text-classification", limit=100
                )
            ]
            query = ""
        else:
            models = [
                "flora/tiny-bert",
                "distilbert/distilbert-base-uncased",
                "google-bert/bert-base-uncased",
                "google-bert/bert-base-chinese",
                "FacebookAI/roberta-base",
                "albert/albert-base-v2",
                "microsoft/deberta-v3-small",
            ]
    else:
        raise ValueError("Unknown provider")
    hits = [n for n in models if query.lower().strip() in n.lower()]
    return {"provider": provider, "models": hits[:160], "total": len(hits)}


def replace_head(model, classes):
    from torch import nn

    for key in ("fc", "classifier", "head", "heads", "last_linear", "score"):
        root = getattr(model, key, None)
        if not isinstance(root, nn.Module):
            continue
        for path, m in reversed(list(root.named_modules())):
            if isinstance(m, nn.Linear):
                layer = nn.Linear(m.in_features, classes, bias=m.bias is not None)
            elif isinstance(m, nn.Conv2d) and m.kernel_size == (1, 1):
                layer = nn.Conv2d(m.in_channels, classes, kernel_size=1, bias=m.bias is not None)
            else:
                continue
            if path:
                name = path.split(".")[-1]
                parent = root.get_submodule(path.rpartition(".")[0])
                setattr(parent, name, layer)
            else:
                setattr(model, key, layer)
            return model
    raise ValueError("No recognized classification head. Supply a custom model to define it.")


def classifier(recipe, classes, shape, restore, run):
    from torch import nn
    from transformers import AutoConfig, AutoModelForSequenceClassification, BertConfig

    from engine.store import read_json, write_json

    name = recipe.name
    if (
        len(shape) != 1
        or not re.fullmatch(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?", name)
        or Path(name).exists()
    ):
        raise ValueError("Use a Hub model ID and a token sequence input")
    if restore:
        if run is None or not (run / "provider.json").is_file():
            raise ValueError("Missing Transformer architecture snapshot")
        opts = read_json(run / "provider.json")
        cfg = AutoConfig.for_model(opts.pop("model_type"), **opts)
    elif name == "flora/tiny-bert":
        if recipe.pretrained:
            raise ValueError("The offline BERT scaffold has no pretrained weights")
        cfg = BertConfig(
            vocab_size=257,
            hidden_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=96,
            num_labels=classes,
            max_position_embeddings=max(128, shape[0]),
            pad_token_id=0,
        )
    else:
        cfg = AutoConfig.from_pretrained(name, trust_remote_code=False, num_labels=classes)
    if recipe.pretrained and not restore:
        core = AutoModelForSequenceClassification.from_pretrained(
            name, config=cfg, ignore_mismatched_sizes=True, trust_remote_code=False, use_safetensors=True
        )
    else:
        core = AutoModelForSequenceClassification.from_config(cfg, trust_remote_code=False)
    if run and not restore:
        write_json(run / "provider.json", core.config.to_dict())

    class Tokens(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = core
            self.pad = cfg.pad_token_id or 0

        def forward(self, x):
            return self.core(input_ids=x, attention_mask=x.ne(self.pad).long()).logits

    return Tokens()


def external(recipe, classes, shape, restore=False, run=None):
    from torch import nn

    if recipe.provider == "transformers":
        return classifier(recipe, classes, shape, restore, run)
    if len(shape) != 3 or shape[0] not in (1, 3):
        raise ValueError("Vision models expect one- or three-channel images")
    weights = recipe.pretrained and not restore
    if recipe.provider == "timm":
        import timm

        if not re.fullmatch(r"[A-Za-z0-9_][a-zA-Z0-9_.-]*", recipe.name) or not timm.is_model(
            recipe.name
        ):
            raise ValueError("Select a registered timm architecture")
        model = timm.create_model(
            recipe.name, pretrained=weights, num_classes=classes, in_chans=shape[0]
        )
        return model
    if recipe.provider != "torchvision":
        raise ValueError("Unsupported recipe")
    import torchvision.models as tv

    if recipe.name not in tv.list_models(module=tv):
        raise ValueError("Select a torchvision classifier")
    # Use consistent initialization paths for loading, even for models whose weights pin output size.
    model = tv.get_model(recipe.name, weights="DEFAULT" if weights else None)
    if hasattr(model, "aux_logits"):
        model.aux_logits = False
    model = replace_head(model, classes)
    if shape[0] == 1:

        class Gray(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                return self.net(x.expand(-1, 3, -1, -1))

        return Gray(model)
    return model
