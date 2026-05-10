from __future__ import annotations

"""Run acoustic QC and speaker-wise normalisation, then reduce neural features.

The acoustic half prepares a row-aligned table for analysis.
The neural half turns large embedding matrices into analysis-friendly views.

Nothing is dropped here. QC flags are added now, but exclusion decisions stay
visible and can be justified later in the analysis stage.
"""

import argparse
import re
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import yaml

try:
    from sklearn.decomposition import PCA
except ImportError:  # pragma: no cover
    PCA = None

try:
    from umap import UMAP
except ImportError:  # pragma: no cover
    UMAP = None


def load_params(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_value(value: Any, root: dict[str, Any]) -> Any:
    """Resolve ${...} references inside params.yaml values."""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            # resolve YAML references once so downstream code only sees concrete values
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


def add_qc_flags(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Flag vowel formant patterns that are unlikely to be trustworthy.

    These flags are meant for reporting and downstream filtering decisions, not
    for deleting rows inside this stage.
    """
    front_vowels = set(config["front_vowels"])
    missing_formants = frame["F1"].isna() | frame["F2"].isna()
    impossible_order = frame["F2"] <= frame["F1"]
    # front vowels with very low F2 are almost always tracker failures
    front_vowel_floor = (
        frame["phoneme"].isin(front_vowels)
        & frame["F2"].lt(float(config["front_vowel_min_f2_hz"]))
    )
    output = frame.copy()
    output["formant_qc_fail"] = missing_formants | impossible_order | front_vowel_floor
    output["group"] = output["l1_status"].astype(str) + "_" + output["gender"].astype(str)
    return output


def compute_lobanov_stats(frame: pd.DataFrame, vowel_set: set[str]) -> pd.DataFrame:
    """Estimate per-speaker means and sds from clean vowel tokens only.

    Lobanov normalisation is defined over a speaker's vowel space, so consonants
    and QC-failed vowels are excluded from the parameter fitting step.
    """
    # fit speaker-level stats on clean vowel tokens only
    valid = frame[
        frame["phoneme"].isin(vowel_set)
        & ~frame["formant_qc_fail"]
    ].copy()
    stats = valid.groupby("speaker_id").agg(
        F1_mean=("F1", "mean"),
        F1_sd=("F1", "std"),
        F2_mean=("F2", "mean"),
        F2_sd=("F2", "std"),
    )
    return stats


def apply_lobanov(frame: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Apply speaker-level Lobanov scaling to the full acoustic table.

    The fitted speaker stats are still applied to consonants and flagged rows so
    the output stays complete and row-aligned with the acoustic input.
    """
    output = frame.merge(stats, on="speaker_id", how="left")

    # apply the clean-vowel speaker stats back to every token for a complete table
    output["F1_norm"] = np.where(
        output["F1_sd"].gt(0),
        (output["F1"] - output["F1_mean"]) / output["F1_sd"],
        np.nan,
    )
    output["F2_norm"] = np.where(
        output["F2_sd"].gt(0),
        (output["F2"] - output["F2_mean"]) / output["F2_sd"],
        np.nan,
    )
    return output.drop(columns=["group", "F1_mean", "F1_sd", "F2_mean", "F2_sd"])


def print_qc_summary(frame: pd.DataFrame) -> None:
    """Report QC failures by phoneme and by speaker group."""
    flagged = frame[frame["formant_qc_fail"]]
    print(f"Total QC-flagged tokens: {len(flagged)}")

    by_phoneme = flagged.groupby("phoneme").size().sort_values(ascending=False)
    print("QC flags by phoneme:")
    if by_phoneme.empty:
        print("none")
    else:
        print(by_phoneme.to_string())

    by_group = flagged.groupby("group").size().sort_values(ascending=False)
    print("QC flags by group:")
    if by_group.empty:
        print("none")
    else:
        print(by_group.to_string())


def print_lobanov_summary(stats: pd.DataFrame) -> None:
    """Show the speaker-level parameters used for normalisation."""
    print("Per-speaker Lobanov stats:")
    if stats.empty:
        print("none")
        return
    print(stats.round(3).to_string())


def load_embedding_matrix(path: Path) -> tuple[np.ndarray, str]:
    """Load one embedding matrix and remember the key it came from."""
    data = np.load(path, allow_pickle=False)
    try:
        # keep the loader permissive because the neural stages may choose different keys
        if "embeddings" in data.files:
            return np.asarray(data["embeddings"]), "embeddings"
        first_key = data.files[0]
        return np.asarray(data[first_key]), first_key
    finally:
        data.close()


def save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def run_pca(
    embeddings: np.ndarray,
    requested_components: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA and return both the transformed data and cumulative variance."""
    if PCA is None:
        raise RuntimeError("scikit-learn is not available")
    # cap components to the data shape so small dry runs still work
    actual_components = min(requested_components, embeddings.shape[0], embeddings.shape[1])
    model = PCA(n_components=actual_components, random_state=random_state)
    transformed = model.fit_transform(embeddings)
    cumulative = np.cumsum(model.explained_variance_ratio_)
    return transformed, cumulative


def run_umap(
    embeddings: np.ndarray,
    n_components: int,
    random_state: int,
    n_neighbors: int,
    min_dist: float,
) -> np.ndarray:
    """Fit one UMAP projection on the full embedding table."""
    if UMAP is None:
        raise RuntimeError("umap-learn is not available")
    model = UMAP(
        n_components=n_components,
        random_state=random_state,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
    )
    return model.fit_transform(embeddings)


def process_neural_model(
    model_name: str,
    input_path: Path,
    output_specs: list[dict[str, Any]],
    config: dict[str, Any],
    overwrite: bool,
) -> None:
    """Materialise every requested reduction for one neural feature file.

    Each projection is saved separately because later analyses use different
    dimensionalities for plotting, clustering, and mixed-effects models.
    """
    # skip outputs independently so one finished reduction does not block the rest
    pending_specs = [spec for spec in output_specs if overwrite or not spec["path"].exists()]
    if not pending_specs:
        print(f"Skipping {model_name} reductions because outputs already exist")
        return

    if not input_path.exists():
        warnings.warn(f"Missing neural input for {model_name}: {input_path}")
        return

    try:
        embeddings, source_key = load_embedding_matrix(input_path)
    except Exception as error:
        warnings.warn(f"Could not load neural input for {model_name}: {error}")
        return

    if embeddings.ndim != 2:
        warnings.warn(f"Expected 2D embeddings for {model_name}, got shape {embeddings.shape}")
        return

    random_state = int(config["random_state"])
    umap_config = config["umap"]
    pca_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    umap_cache: dict[int, np.ndarray] = {}

    for spec in pending_specs:
        path = spec["path"]
        try:
            if spec["method"] == "pca":
                n_components = int(spec["n_components"])
                if n_components not in pca_cache:
                    pca_cache[n_components] = run_pca(
                        embeddings=embeddings,
                        requested_components=n_components,
                        random_state=random_state,
                    )
                transformed, cumulative = pca_cache[n_components]
                save_npz(
                    path,
                    embeddings=transformed,
                    source_key=np.array(source_key),
                    requested_components=np.array(n_components),
                    actual_components=np.array(transformed.shape[1]),
                    cumulative_explained_variance=cumulative,
                )
                print(
                    f"{model_name} PCA{transformed.shape[1]} cumulative explained variance: "
                    f"{cumulative[-1]:.4f}"
                )
            else:
                n_components = int(spec["n_components"])
                if n_components not in umap_cache:
                    umap_cache[n_components] = run_umap(
                        embeddings=embeddings,
                        n_components=n_components,
                        random_state=random_state,
                        n_neighbors=int(umap_config["n_neighbors"]),
                        min_dist=float(umap_config["min_dist"]),
                    )
                transformed = umap_cache[n_components]
                save_npz(
                    path,
                    embeddings=transformed,
                    source_key=np.array(source_key),
                    requested_components=np.array(n_components),
                    actual_components=np.array(transformed.shape[1]),
                )
                print(f"Wrote {path}")
                continue

            print(f"Wrote {path}")
        except Exception as error:
            warnings.warn(f"Could not compute {spec['label']} for {model_name}: {error}")


def build_neural_specs(params: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build the reduction plan from params.yaml so file names stay configurable."""
    dims = params["normalise"]["neural_dimensionality"]
    return {
        "whisper": {
            "input": Path(params["paths"]["whisper_npz"]),
            "outputs": [
                {
                    "label": "PCA2",
                    "method": "pca",
                    "n_components": int(dims["visualisation"]),
                    "path": Path(params["paths"]["whisper_pca2_npz"]),
                },
                {
                    "label": "PCA50",
                    "method": "pca",
                    "n_components": int(dims["clustering"]),
                    "path": Path(params["paths"]["whisper_pca50_npz"]),
                },
                {
                    "label": "PCA5",
                    "method": "pca",
                    "n_components": int(dims["mixed_effects"]),
                    "path": Path(params["paths"]["whisper_pca5_npz"]),
                },
                {
                    "label": "UMAP2",
                    "method": "umap",
                    "n_components": int(dims["visualisation"]),
                    "path": Path(params["paths"]["whisper_umap2_npz"]),
                },
            ],
        },
        "xlsr": {
            "input": Path(params["paths"]["xlsr_npz"]),
            "outputs": [
                {
                    "label": "PCA2",
                    "method": "pca",
                    "n_components": int(dims["visualisation"]),
                    "path": Path(params["paths"]["xlsr_pca2_npz"]),
                },
                {
                    "label": "PCA50",
                    "method": "pca",
                    "n_components": int(dims["clustering"]),
                    "path": Path(params["paths"]["xlsr_pca50_npz"]),
                },
                {
                    "label": "PCA5",
                    "method": "pca",
                    "n_components": int(dims["mixed_effects"]),
                    "path": Path(params["paths"]["xlsr_pca5_npz"]),
                },
                {
                    "label": "UMAP2",
                    "method": "umap",
                    "n_components": int(dims["visualisation"]),
                    "path": Path(params["paths"]["xlsr_umap2_npz"]),
                },
            ],
        },
    }


def main() -> None:
    """Run acoustic normalisation and any available neural reductions."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_params = load_params(Path("params.yaml"))
    params = resolve_value(raw_params, raw_params)
    config = params["normalise"]

    acoustic_input = Path(params["paths"]["acoustic_csv"])
    acoustic_output = Path(params["paths"]["acoustic_norm_csv"])
    if args.overwrite or not acoustic_output.exists():
        acoustic_frame = pd.read_csv(acoustic_input)
        acoustic_frame = add_qc_flags(acoustic_frame, config)
        vowel_set = set(params["extract_acoustics"]["vowel_inventory"])
        stats = compute_lobanov_stats(acoustic_frame, vowel_set)
        normalised = apply_lobanov(acoustic_frame, stats)
        acoustic_output.parent.mkdir(parents=True, exist_ok=True)
        normalised.to_csv(acoustic_output, index=False)
        print(f"Wrote {acoustic_output}")
        print_lobanov_summary(stats)
        print_qc_summary(acoustic_frame)
    else:
        print(f"Skipping acoustic normalisation because {acoustic_output} already exists")

    neural_specs = build_neural_specs(params)
    # the neural half can run independently once those upstream files exist
    for model_name, spec in neural_specs.items():
        process_neural_model(
            model_name=model_name,
            input_path=spec["input"],
            output_specs=spec["outputs"],
            config=config,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
