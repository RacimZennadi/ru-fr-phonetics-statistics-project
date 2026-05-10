from __future__ import annotations

"""Build reduced embedding views and metadata joins for each neural layer."""

from pathlib import Path
from typing import Any
import re

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from umap import UMAP


def load_params(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_value(value: Any, root: dict[str, Any]) -> Any:
    """Resolve ${...} references inside params.yaml values."""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            current: Any = root
            for part in match.group(1).split("."):
                current = current[part]
            return str(resolve_value(current, root))

        return pattern.sub(replace, value)

    if isinstance(value, dict):
        return {key: resolve_value(item, root) for key, item in value.items()}

    if isinstance(value, list):
        return [resolve_value(item, root) for item in value]

    return value


def load_npz_layers(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path)
    try:
        return {key: np.asarray(data[key]) for key in data.files}
    finally:
        data.close()


def parse_layer_name(layer_key: str) -> int:
    match = re.fullmatch(r"layer_(\d+)", layer_key)
    if not match:
        raise ValueError(f"Unexpected layer key: {layer_key}")
    return int(match.group(1))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_array(path: Path, array: np.ndarray, written: list[tuple[Path, tuple[int, ...]]]) -> None:
    if path.exists():
        print(f"exists: {path}")
        return
    ensure_parent(path)
    np.save(path, array)
    written.append((path, array.shape))


def save_pickle(path: Path, obj: Any, written: list[tuple[Path, str]]) -> None:
    if path.exists():
        print(f"exists: {path}")
        return
    ensure_parent(path)
    joblib.dump(obj, path)
    written.append((path, "pkl"))


def save_csv(path: Path, frame: pd.DataFrame, written: list[tuple[Path, tuple[int, int]]]) -> None:
    if path.exists():
        print(f"exists: {path}")
        return
    ensure_parent(path)
    frame.to_csv(path, index=False)
    written.append((path, frame.shape))


def save_npz(path: Path, arrays: dict[str, np.ndarray], written: list[tuple[Path, dict[str, tuple[int, ...]]]]) -> None:
    if path.exists():
        print(f"exists: {path}")
        return
    ensure_parent(path)
    np.savez(path, **arrays)
    written.append((path, {key: value.shape for key, value in arrays.items()}))


def build_meta(tokens: pd.DataFrame) -> pd.DataFrame:
    """Build the shared row-aligned metadata table for embedding outputs."""
    meta = tokens.loc[:, ["speaker_id", "l1_status", "gender", "phoneme", "duration_ms", "sentence_id"]].copy()
    meta.insert(0, "token_idx", np.arange(len(tokens), dtype=int))
    return meta


def fit_pca(matrix: np.ndarray, n_components: int, random_state: int) -> tuple[np.ndarray, PCA]:
    model = PCA(n_components=n_components, random_state=random_state)
    transformed = model.fit_transform(matrix).astype(np.float32)
    return transformed, model


def fit_umap(matrix: np.ndarray, random_state: int, n_neighbors: int, min_dist: float) -> np.ndarray:
    model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    return model.fit_transform(matrix).astype(np.float32)


def process_model(
    model_name: str,
    input_path: Path,
    bundle_path: Path,
    embeddings_dir: Path,
    tokens: pd.DataFrame,
    config: dict[str, Any],
) -> list[tuple[Path, Any]]:
    written: list[tuple[Path, Any]] = []
    layers = load_npz_layers(input_path)
    bundle_arrays: dict[str, np.ndarray] = {}
    meta = build_meta(tokens)
    dims = config["pca_components"]
    random_state = int(config["random_state"])
    n_neighbors = int(config["umap_n_neighbors"])
    min_dist = float(config["umap_min_dist"])

    for layer_key in sorted(layers, key=parse_layer_name):
        matrix = layers[layer_key]
        if matrix.shape[0] != len(tokens):
            raise ValueError(
                f"{model_name} {layer_key} has {matrix.shape[0]} rows, expected {len(tokens)}"
            )

        layer_num = parse_layer_name(layer_key)
        prefix = embeddings_dir / f"{model_name}_layer{layer_num}"
        pca2_path = prefix.with_name(f"{prefix.name}_pca2.npy")
        pca5_path = prefix.with_name(f"{prefix.name}_pca5.npy")
        pca50_path = prefix.with_name(f"{prefix.name}_pca50.npy")
        pca50_pkl_path = prefix.with_name(f"{prefix.name}_pca50.pkl")
        umap2_path = prefix.with_name(f"{prefix.name}_umap2.npy")
        meta_path = prefix.with_name(f"{prefix.name}_meta.csv")

        layer_paths = [pca2_path, pca5_path, pca50_path, pca50_pkl_path, umap2_path, meta_path]
        need_bundle_array = not bundle_path.exists()
        if all(path.exists() for path in layer_paths):
            for path in layer_paths:
                print(f"exists: {path}")
            if need_bundle_array:
                bundle_arrays[layer_key] = np.load(pca2_path)
            continue

        pca2, _ = fit_pca(matrix, int(dims["visualisation"]), random_state)
        pca5, _ = fit_pca(matrix, int(dims["mixed_effects"]), random_state)
        pca50, pca50_model = fit_pca(matrix, int(dims["clustering"]), random_state)
        umap2 = fit_umap(pca50, random_state, n_neighbors, min_dist)

        save_array(pca2_path, pca2, written)
        save_array(pca5_path, pca5, written)
        save_array(pca50_path, pca50, written)
        save_pickle(pca50_pkl_path, pca50_model, written)
        save_array(umap2_path, umap2, written)
        save_csv(meta_path, meta, written)

        bundle_arrays[layer_key] = pca2

    save_npz(bundle_path, bundle_arrays, written)
    return written


def main() -> None:
    raw_params = load_params(Path("params.yaml"))
    params = resolve_value(raw_params, raw_params)
    config = params["embed"]
    tokens = pd.read_csv(Path(params["paths"]["phoneme_tokens_csv"]))
    embeddings_dir = Path(params["paths"]["embeddings_dir"])

    written: list[tuple[Path, Any]] = []
    written.extend(
        process_model(
            model_name="whisper",
            input_path=Path(params["paths"]["whisper_npz"]),
            bundle_path=Path(params["paths"]["whisper_pca_npz"]),
            embeddings_dir=embeddings_dir,
            tokens=tokens,
            config=config,
        )
    )
    written.extend(
        process_model(
            model_name="xlsr",
            input_path=Path(params["paths"]["xlsr_npz"]),
            bundle_path=Path(params["paths"]["xlsr_pca_npz"]),
            embeddings_dir=embeddings_dir,
            tokens=tokens,
            config=config,
        )
    )

    print("Summary:")
    for path, shape in written:
        print(f"{path}: {shape}")


if __name__ == "__main__":
    main()
