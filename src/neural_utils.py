from __future__ import annotations

"""Shared helpers for neural embedding extraction stages."""

import argparse
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
import yaml
from tqdm import tqdm

from extract_acoustics import build_stem


TensorDictFn = Callable[[torch.Tensor], dict[int, torch.Tensor]]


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--speaker")
    parser.add_argument("--layer", type=int)
    return parser.parse_args()


def flatten_layer_sets(layer_sets: dict[str, list[int]], single_layer: int | None) -> list[int]:
    """Collect the requested layers into a stable sorted list."""
    if single_layer is not None:
        return [single_layer]

    layers = sorted({int(layer) for values in layer_sets.values() for layer in values})
    if not layers:
        raise ValueError("No layers configured")
    return layers


def build_wav_path(row: pd.Series, params: dict[str, Any]) -> Path:
    speaker_root = Path(params["paths"]["speaker_root"])
    stem = build_stem(row, params["extract_acoustics"])
    suffix = params["extract_acoustics"]["wav_suffix"]
    return speaker_root / str(row["speaker_id"]) / f"{stem}{suffix}"


def prepare_tokens(
    params: dict[str, Any],
    speaker_id: str | None,
) -> pd.DataFrame:
    """Load the token table and attach wav paths for grouping."""
    tokens = pd.read_csv(Path(params["paths"]["phoneme_tokens_csv"]))
    if speaker_id:
        tokens = tokens[tokens["speaker_id"] == speaker_id].copy()
        if tokens.empty:
            raise SystemExit(f"No tokens found for speaker {speaker_id}")

    tokens["wav_path"] = tokens.apply(lambda row: str(build_wav_path(row, params)), axis=1)
    return tokens


def load_audio(path: Path, target_rate: int) -> torch.Tensor:
    """Load audio, mix down if needed, and resample to the model rate."""
    waveform, sample_rate = sf.read(path, always_2d=True)
    audio = torch.from_numpy(waveform.astype(np.float32)).transpose(0, 1)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)

    if sample_rate != target_rate:
        audio = torchaudio.functional.resample(audio, sample_rate, target_rate)

    return audio.squeeze(0)


def empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def map_frames(
    onset: float,
    offset: float,
    frame_rate: float,
    frame_count: int,
) -> tuple[int, int, bool]:
    """Map a token interval to overlapping frame indices.

    Frame indices are clipped to the model output length so short files and
    padded model outputs can be handled with one path.
    """
    start_frame = int(math.floor(onset * frame_rate))
    end_frame = int(math.ceil(offset * frame_rate))
    used_fallback = False

    if end_frame <= start_frame:
        end_frame = start_frame + 1
        used_fallback = True
        warnings.warn(
            f"Single-frame fallback for interval {onset:.4f}-{offset:.4f}s"
        )

    if frame_count <= 0:
        return 0, 0, used_fallback

    start_frame = min(max(start_frame, 0), frame_count - 1)
    end_frame = min(max(end_frame, start_frame + 1), frame_count)
    return start_frame, end_frame, used_fallback


def zero_vectors(layer_list: list[int], hidden_size: int, count: int) -> dict[int, np.ndarray]:
    return {
        layer: np.zeros((count, hidden_size), dtype=np.float32)
        for layer in layer_list
    }


def collect_group_embeddings(
    group: pd.DataFrame,
    hidden_states: dict[int, torch.Tensor],
    layer_list: list[int],
    frame_rate: float,
    hidden_size: int,
) -> tuple[dict[int, np.ndarray], int]:
    """Average-pool overlapping frames for each token and layer."""
    count = len(group)
    arrays = {
        layer: np.zeros((count, hidden_size), dtype=np.float32)
        for layer in layer_list
    }
    fallback_count = 0
    first_layer = layer_list[0]
    frame_count = int(hidden_states[first_layer].shape[0])

    for position, (_, row) in enumerate(group.iterrows()):
        start_frame, end_frame, used_fallback = map_frames(
            onset=float(row["onset"]),
            offset=float(row["offset"]),
            frame_rate=frame_rate,
            frame_count=frame_count,
        )
        if used_fallback:
            fallback_count += 1

        # pooling only the overlapping frames follows Equation 1 from the brief
        for layer in layer_list:
            frame_slice = hidden_states[layer][start_frame:end_frame]
            pooled = frame_slice.mean(dim=0)
            arrays[layer][position] = pooled.detach().cpu().numpy().astype(np.float32)

    return arrays, fallback_count


def assemble_output(
    tokens: pd.DataFrame,
    feature_map: dict[int, dict[int, np.ndarray]],
    layer_list: list[int],
    hidden_size: int,
) -> dict[str, np.ndarray]:
    """Restore token order so each layer matrix matches the input token table."""
    output: dict[str, np.ndarray] = {}
    for layer in layer_list:
        matrix = np.zeros((len(tokens), hidden_size), dtype=np.float32)
        for row_index, vectors in feature_map.items():
            matrix[row_index] = vectors[layer]
        output[f"layer_{layer}"] = matrix
    return output


def print_summary(
    model_name: str,
    layers: list[int],
    total_tokens: int,
    fallback_count: int,
    matrices: dict[str, np.ndarray],
    output_path: Path | None,
) -> None:
    print(f"Model: {model_name}")
    print(f"Layers: {layers}")
    print(f"Total tokens processed: {total_tokens}")
    share = (fallback_count / total_tokens * 100.0) if total_tokens else 0.0
    print(f"Single-frame fallback: {fallback_count} ({share:.2f}%)")
    if output_path is not None:
        print(f"Output file: {output_path}")
    for key, matrix in matrices.items():
        print(f"{key}: {matrix.shape}")


def run_extraction(
    *,
    params: dict[str, Any],
    model_name: str,
    output_path: Path,
    layer_sets: dict[str, list[int]],
    hidden_size: int,
    frame_rate: float,
    sample_rate: int,
    infer_hidden_states: TensorDictFn,
    args: argparse.Namespace,
) -> None:
    """Run one neural extraction stage end to end."""
    if output_path.exists() and not args.overwrite and not args.speaker:
        print(f"Skipping extraction because {output_path} already exists")
        return

    layer_list = flatten_layer_sets(layer_sets, args.layer)
    tokens = prepare_tokens(params, args.speaker)
    feature_map: dict[int, dict[int, np.ndarray]] = {}
    fallback_count = 0

    grouped = list(tokens.groupby("wav_path", sort=True))
    for wav_path, group in tqdm(grouped, desc="wav files"):
        wav_file = Path(wav_path)
        if not wav_file.exists():
            warnings.warn(f"Missing wav file: {wav_file}")
            zeros = zero_vectors(layer_list, hidden_size, len(group))
            for position, row_index in enumerate(group.index):
                feature_map[row_index] = {
                    layer: zeros[layer][position]
                    for layer in layer_list
                }
            continue

        try:
            audio = load_audio(wav_file, sample_rate)
        except Exception as error:
            warnings.warn(f"Could not load wav file {wav_file.name}: {error}")
            zeros = zero_vectors(layer_list, hidden_size, len(group))
            for position, row_index in enumerate(group.index):
                feature_map[row_index] = {
                    layer: zeros[layer][position]
                    for layer in layer_list
                }
            continue

        try:
            hidden_states = infer_hidden_states(audio)
            arrays, group_fallback = collect_group_embeddings(
                group=group,
                hidden_states=hidden_states,
                layer_list=layer_list,
                frame_rate=frame_rate,
                hidden_size=hidden_size,
            )
            fallback_count += group_fallback
            for position, row_index in enumerate(group.index):
                feature_map[row_index] = {
                    layer: arrays[layer][position]
                    for layer in layer_list
                }
        except Exception as error:
            warnings.warn(f"Neural extraction failed for {wav_file.name}: {error}")
            zeros = zero_vectors(layer_list, hidden_size, len(group))
            for position, row_index in enumerate(group.index):
                feature_map[row_index] = {
                    layer: zeros[layer][position]
                    for layer in layer_list
                }
        finally:
            if "hidden_states" in locals():
                del hidden_states
            del audio
            empty_cache()

    matrices = assemble_output(tokens, feature_map, layer_list, hidden_size)

    if args.speaker:
        print_summary(
            model_name=model_name,
            layers=layer_list,
            total_tokens=len(tokens),
            fallback_count=fallback_count,
            matrices=matrices,
            output_path=None,
        )
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **matrices)
    print_summary(
        model_name=model_name,
        layers=layer_list,
        total_tokens=len(tokens),
        fallback_count=fallback_count,
        matrices=matrices,
        output_path=output_path,
    )
