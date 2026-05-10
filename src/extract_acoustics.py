from __future__ import annotations

"""Extract acoustic measurements for every phoneme token.

This stage reads the parsed token table, groups tokens by recording, loads each
wav once, and adds formant, pitch, and spectral measurements.

It keeps every token, even if some measurements fail, so later analyses can
report missingness explicitly instead of silently shrinking the dataset.
"""

import argparse
import re
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import parselmouth
import yaml


FEATURE_COLUMNS = [
    "F1",
    "F2",
    "F3",
    "f0",
    "SCG",
    "F1_25",
    "F2_25",
    "F1_75",
    "F2_75",
]


def load_params(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_value(value: Any, root: dict[str, Any]) -> Any:
    """Resolve ${...} references inside params.yaml values."""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            # keep path and parameter aliases in YAML instead of duplicating values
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


def build_stem(row: pd.Series, config: dict[str, Any]) -> str:
    """Rebuild the original recording stem from token metadata."""
    l1_value = str(row["l1_status"]).lower()
    suffix_map = config["l1_filename_map"]
    if l1_value not in suffix_map:
        raise ValueError(f"Unknown L1 status for filename mapping: {l1_value}")

    speaker_slug = str(row["speaker_id"]).lower()
    repetition = int(row["repetition"])
    sentence_id = int(row["sentence_id"])
    return f"{speaker_slug}_{suffix_map[l1_value]}_list{repetition}_FRcorp{sentence_id}"


def build_wav_path(row: pd.Series, params: dict[str, Any]) -> Path:
    """Map one token row back to the wav file it came from."""
    speaker_root = Path(params["paths"]["speaker_root"])
    config = params["extract_acoustics"]
    stem = build_stem(row, config)
    return speaker_root / str(row["speaker_id"]) / f"{stem}{config['wav_suffix']}"


def extract_formants(
    formant_track: parselmouth.Formant,
    time_point: float,
    include_f3: bool,
) -> dict[str, float]:
    """Read midpoint formants from an existing Burg track.

    F3 is only meaningful for vowel analyses in this project, so non-vowels
    keep it as NaN rather than forcing a dubious value.
    """
    values = {
        "F1": float(formant_track.get_value_at_time(1, time_point)),
        "F2": float(formant_track.get_value_at_time(2, time_point)),
    }
    values["F3"] = float(formant_track.get_value_at_time(3, time_point)) if include_f3 else np.nan
    return values


def extract_pitch(sound: parselmouth.Sound, floor_hz: float, ceiling_hz: float) -> float:
    """Return mean voiced f0 for a token, or NaN if it is effectively unvoiced."""
    pitch = sound.to_pitch_ac(time_step=None, pitch_floor=floor_hz, pitch_ceiling=ceiling_hz)
    values = pitch.selected_array["frequency"]
    voiced = values[values > 0]
    if voiced.size == 0:
        return np.nan
    return float(voiced.mean())


def extract_scg(sound: parselmouth.Sound) -> float:
    return float(sound.to_spectrum().get_center_of_gravity())


def make_segment(sound: parselmouth.Sound, onset: float, offset: float) -> parselmouth.Sound:
    # preserve_times=False makes each token segment start at t=0
    return sound.extract_part(
        from_time=onset,
        to_time=offset,
        preserve_times=False,
    )


def build_feature_row(
    row: pd.Series,
    sound: parselmouth.Sound,
    config: dict[str, Any],
) -> dict[str, float]:
    """Extract all acoustic features for one token from one already-loaded wav.

    The measurement policy follows the project brief: midpoint formants for
    everyone, F3 for vowels, SCG for fricatives, and 25/75 formants for long
    vowels only.
    """
    onset = float(row["onset"])
    offset = float(row["offset"])
    duration_ms = float(row["duration_ms"])
    gender = str(row["gender"]).lower()
    phoneme = str(row["phoneme"])
    vowel_set = set(config["vowel_inventory"])
    fricative_set = set(config["fricative_set"])
    is_vowel = phoneme in vowel_set
    is_fricative = phoneme in fricative_set
    max_formant = float(config["max_formant_hz"][gender])
    n_formants = int(config["n_formants"])
    segment = make_segment(sound, onset, offset)
    formant_track = segment.to_formant_burg(
        time_step=None,
        max_number_of_formants=n_formants,
        maximum_formant=max_formant,
    )
    # midpoint is queried in the local segment timeline, not the source wav
    local_midpoint = (offset - onset) / 2.0
    values = {column: np.nan for column in FEATURE_COLUMNS}
    values.update(extract_formants(formant_track, local_midpoint, include_f3=is_vowel))

    if config["extract_f0"]:
        floor_hz = float(config["f0_floor_hz"])
        ceiling_hz = float(config["f0_ceiling_hz"][gender])
        try:
            # pitch can fail on very short or awkward segments, which is fine
            values["f0"] = extract_pitch(segment, floor_hz=floor_hz, ceiling_hz=ceiling_hz)
        except Exception:
            values["f0"] = np.nan

    if config["extract_scg"] and is_fricative:
        try:
            # SCG is only requested for fricatives, where it is phonologically useful
            values["SCG"] = extract_scg(segment)
        except Exception:
            values["SCG"] = np.nan

    if duration_ms > float(config["long_vowel_threshold_ms"]) and is_vowel:
        # keep trajectory measurements separate so midpoint analyses stay untouched
        local_25 = (offset - onset) * 0.25
        local_75 = (offset - onset) * 0.75
        try:
            values["F1_25"] = float(formant_track.get_value_at_time(1, local_25))
            values["F2_25"] = float(formant_track.get_value_at_time(2, local_25))
            values["F1_75"] = float(formant_track.get_value_at_time(1, local_75))
            values["F2_75"] = float(formant_track.get_value_at_time(2, local_75))
        except Exception:
            values["F1_25"] = np.nan
            values["F2_25"] = np.nan
            values["F1_75"] = np.nan
            values["F2_75"] = np.nan

    return values


def summarise_features(frame: pd.DataFrame) -> None:
    """Print the feature-level missingness summary requested in the brief."""
    print(f"Total rows processed: {len(frame)}")
    for column in FEATURE_COLUMNS:
        missing = int(frame[column].isna().sum())
        share = (missing / len(frame) * 100.0) if len(frame) else 0.0
        print(f"{column}: {missing} NaN ({share:.2f}%)")


def main() -> None:
    """Run full extraction or a single-speaker dry run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_params = load_params(Path("params.yaml"))
    params = resolve_value(raw_params, raw_params)
    input_path = Path(params["paths"]["phoneme_tokens_csv"])
    output_path = Path(params["paths"]["acoustic_csv"])
    config = params["extract_acoustics"]

    if output_path.exists() and not args.overwrite and not args.speaker:
        print(f"Skipping extract_acoustics because {output_path} already exists")
        return

    tokens = pd.read_csv(input_path)
    if args.speaker:
        # dry runs make it easier to sanity-check one speaker before a full pass
        tokens = tokens[tokens["speaker_id"] == args.speaker].copy()
        if tokens.empty:
            raise SystemExit(f"No tokens found for speaker {args.speaker}")

    tokens["wav_path"] = tokens.apply(lambda row: str(build_wav_path(row, params)), axis=1)
    sample_wav = Path(tokens["wav_path"].iloc[0])
    if not sample_wav.exists():
        raise SystemExit(f"Could not find expected wav file: {sample_wav}")

    feature_map: dict[int, dict[str, float]] = {}
    for wav_path, group in tokens.groupby("wav_path", sort=True):
        # process one recording at a time so each wav is loaded only once
        wav_file = Path(wav_path)
        if not wav_file.exists():
            warnings.warn(f"Missing wav file: {wav_file}")
            for row_index in group.index:
                feature_map[row_index] = {column: np.nan for column in FEATURE_COLUMNS}
            continue

        try:
            sound = parselmouth.Sound(str(wav_file))
        except Exception as error:
            warnings.warn(f"Could not load wav file {wav_file.name}: {error}")
            for row_index in group.index:
                feature_map[row_index] = {column: np.nan for column in FEATURE_COLUMNS}
            continue

        for row_index, row in group.iterrows():
            try:
                feature_map[row_index] = build_feature_row(row, sound, config)
            except Exception as error:
                warnings.warn(
                    f"Token failed for {row['speaker_id']} sentence {row['sentence_id']} "
                    f"phoneme {row['phoneme']}: {error}"
                )
                feature_map[row_index] = {column: np.nan for column in FEATURE_COLUMNS}

    features = pd.DataFrame.from_dict(feature_map, orient="index")
    # reindex to the original token order so the output stays row-aligned
    features = features.reindex(tokens.index)[FEATURE_COLUMNS]
    output = pd.concat([tokens.drop(columns=["wav_path"]), features], axis=1)

    if args.speaker:
        print(f"Speaker dry run: {args.speaker}")
        summarise_features(output)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(f"Wrote {output_path}")
    summarise_features(output)


if __name__ == "__main__":
    main()
