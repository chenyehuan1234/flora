"""Label-free raw input projections. Labels are added only after fitting."""

import inspect

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from ..config import RunConfig
from ..results import Embedding
from ..store import data_dir, read_json, write_json
from .pipeline import Samples


def projection(dataset, method, progress):
    if method not in {"pca", "tsne"}:
        raise ValueError("Choose pca or tsne")
    cache = data_dir(dataset) / ("projection-" + method + ".json")
    if cache.exists():
        return Embedding.model_validate(read_json(cache)).model_dump(mode="json")
    d = Samples(RunConfig(dataset=dataset), "all")
    ids = np.sort(np.random.default_rng(42).choice(len(d), min(2400, len(d)), replace=False))
    features = []
    labels = []
    image = d.entry.kind in {"image", "segmentation"}
    for j, i in enumerate(ids.tolist()):
        value, c, _ = d.raw(i)
        if image:
            value = np.asarray(value.convert("RGB").resize((12, 12)), dtype=np.float32).reshape(-1) / 255
        features.append(value)
        labels.append(c)
        if j % 128 == 0:
            progress(0.5 * j / len(ids), f"Reading input features · {j:,} / {len(ids):,}")
    if d.entry.kind == "text":
        x = (
            HashingVectorizer(n_features=512, analyzer="char", ngram_range=(1, 3))
            .transform(features)
            .toarray()
        )
        note = "Hashed character n-grams"
    elif image:
        x = np.stack(features)
        note = "12×12 RGB pixels"
    else:
        x = StandardScaler().fit_transform(features)
        note = "Standardized numeric features"
    if x.shape[1] == 1:
        x = np.column_stack([x, np.zeros(len(x))])
    progress(0.56, "Projecting raw features without labels")
    if len(x) < 7 or np.max(x.std(axis=0)) == 0:
        method = "pca"
    if method == "pca":
        points = PCA(n_components=2, random_state=42).fit_transform(x)
    else:
        # Bound input size for deterministic, fast single-user CPU projection.
        if x.shape[1] > 40 and len(x) > 40:
            x = PCA(n_components=40, random_state=42).fit_transform(x)
        steps = "max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"
        points = TSNE(
            perplexity=min(30, (len(x) - 1) / 3),
            random_state=42,
            init="pca",
            learning_rate="auto",
            n_jobs=1,
            **{steps: 550},
        ).fit_transform(x)
    shifted = points - points.min(axis=0)
    scaled = shifted / np.clip(shifted.max(axis=0), 1e-8, None)
    result = Embedding(
        method=method,
        note=note + " · labels used for color only",
        total=len(d),
        points=[
            (round(float(x), 6), round(float(y), 6), int(label), int(i))
            for (x, y), label, i in zip(scaled, labels, ids)
        ],
    )
    data = result.model_dump(mode="json")
    write_json(cache, data)
    return data
