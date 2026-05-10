from __future__ import annotations

"""Build one phoneme-level table from the aligned corpus files.

The main job here is to line up metadata with TextGrid phone intervals and
emit a flat CSV that later stages can trust.

The corpus is spread across metadata, TextGrids, transcripts, and word timing
files, so this stage turns that bundle into one analysis-ready table.
"""

import argparse
import re
from pathlib import Path
from typing import Any
import warnings

import pandas as pd
import yaml


def load_params(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def resolve_value(value: Any, root: dict[str, Any]) -> Any:
    """Resolve ${...} references inside params.yaml values."""
    if isinstance(value, str):
        pattern = re.compile(r"\$\{([^}]+)\}")

        def replace(match: re.Match[str]) -> str:
            # params.yaml uses nested references, so resolve them lazily here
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


def read_metadata(params: dict[str, Any]) -> dict[str, dict[str, str]]:
    """Return speaker metadata keyed by speaker id.

    Later stages only need L1 status and gender, so keep this mapping small.
    """
    metadata_path = Path(params["paths"]["metadata_csv"])
    config = params["parse_corpus"]
    frame = pd.read_csv(metadata_path, sep=config["metadata_separator"])
    frame.columns = [column.strip() for column in frame.columns]
    frame[config["speaker_id_column"]] = frame[config["speaker_id_column"]].astype(str).str.strip()
    frame[config["l1_column"]] = frame[config["l1_column"]].astype(str).str.strip().str.lower()
    frame[config["gender_column"]] = frame[config["gender_column"]].astype(str).str.strip().str.lower()
    return frame.set_index(config["speaker_id_column"])[
        [config["l1_column"], config["gender_column"]]
    ].rename(
        columns={
            config["l1_column"]: "l1_status",
            config["gender_column"]: "gender",
        }
    ).to_dict(orient="index")


def parse_textgrid_intervals(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Parse a simple Praat TextGrid into tier -> interval records.

    The corpus uses plain text TextGrids with a stable layout, so a lightweight
    parser is enough and keeps this stage dependency-free.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    tiers: dict[str, list[dict[str, Any]]] = {}
    current_tier: str | None = None
    current_intervals: list[dict[str, Any]] = []
    current_interval: dict[str, Any] | None = None

    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("name = "):
            # TextGrid tiers are serialized sequentially, so flush the previous one first
            if current_interval is not None:
                current_intervals.append(current_interval)
                current_interval = None
            if current_tier is not None:
                tiers[current_tier] = current_intervals
            current_tier = line.split("=", 1)[1].strip().strip('"')
            current_intervals = []
            continue

        if line.startswith("intervals ["):
            if current_interval is not None:
                current_intervals.append(current_interval)
            current_interval = {}
            continue

        if current_interval is None:
            continue

        if line.startswith("xmin = "):
            current_interval["xmin"] = float(line.split("=", 1)[1].strip())
            continue

        if line.startswith("xmax = "):
            current_interval["xmax"] = float(line.split("=", 1)[1].strip())
            continue

        if line.startswith("text = "):
            current_interval["text"] = line.split("=", 1)[1].strip().strip('"')

    if current_interval is not None:
        current_intervals.append(current_interval)
    if current_tier is not None:
        tiers[current_tier] = current_intervals

    return tiers


def choose_phone_tier(tiers: dict[str, list[dict[str, Any]]], names: list[str]) -> list[dict[str, Any]] | None:
    """Pick the first tier whose name matches one of the configured phone tiers."""
    lowered = {name.lower(): intervals for name, intervals in tiers.items()}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return None


def parse_filename(stem: str, pattern: str) -> tuple[str, int]:
    """Extract sentence and repetition ids from a corpus filename stem."""
    match = re.match(pattern, stem)
    if not match:
        raise ValueError(f"Could not parse filename: {stem}")
    sentence_id = int(match.group("sentence_id"))
    repetition = int(match.group("repetition"))
    return sentence_id, repetition


def normalise_phoneme_label(label: str, config: dict[str, Any]) -> str:
    """Clean annotation noise while keeping the underlying phone label."""
    value = label.strip()

    for prefix in config.get("strip_label_prefixes", []):
        # a few files carry annotation notes in the label itself
        if value.startswith(prefix):
            value = value[len(prefix):].strip()
            break

    replacements = config.get("phoneme_replacements", {})
    value = replacements.get(value, value)

    for marker in config.get("strip_label_characters", []):
        value = value.replace(marker, "")

    value = re.sub(r"\s+", " ", value).strip()
    return replacements.get(value, value)


def iter_token_rows(
    textgrid_path: Path,
    metadata: dict[str, dict[str, str]],
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Yield token rows for one recording.

    This is where corpus-specific file matching happens: one TextGrid plus its
    sibling words and transcript files become phoneme token rows.

    The words and transcript files are checked for consistency now even though
    the phoneme table itself is driven by the phone tier.
    """
    config = params["parse_corpus"]
    stem = textgrid_path.stem
    sentence_id, repetition = parse_filename(stem, config["filename_pattern"])
    speaker_id = textgrid_path.parent.name

    if speaker_id not in metadata:
        warnings.warn(f"Missing metadata for speaker {speaker_id}")
        return []

    words_path = textgrid_path.with_name(f"{stem}{config['words_suffix']}")
    transcript_path = textgrid_path.with_name(f"{stem}{config['transcript_suffix']}")

    if not words_path.exists():
        warnings.warn(f"Missing words file for {stem}")
    else:
        try:
            pd.read_csv(
                words_path,
                sep=config["words_separator"],
                header=None,
                names=["word", "onset", "offset"],
            )
        except Exception as error:
            warnings.warn(f"Malformed words file for {stem}: {error}")
    if not transcript_path.exists():
        warnings.warn(f"Missing transcript file for {stem}")
    else:
        try:
            transcript_path.read_text(encoding="utf-8", errors="replace")
        except Exception as error:
            warnings.warn(f"Could not read transcript for {stem}: {error}")

    try:
        tiers = parse_textgrid_intervals(textgrid_path)
    except Exception as error:
        warnings.warn(f"Could not parse TextGrid {textgrid_path.name}: {error}")
        return []

    phone_intervals = choose_phone_tier(tiers, config["phone_tier_names"])
    if phone_intervals is None:
        warnings.warn(f"No phone tier found in {textgrid_path.name}")
        return []

    silence_labels = {label.strip().lower() for label in config["silence_labels"]}
    speaker_meta = metadata[speaker_id]
    rows: list[dict[str, Any]] = []

    for interval in phone_intervals:
        raw_phoneme = str(interval.get("text", "")).strip()
        phoneme = normalise_phoneme_label(raw_phoneme, config)
        # skip silence and empty intervals because they are not phoneme tokens
        if raw_phoneme.lower() in silence_labels or phoneme.lower() in silence_labels or not phoneme:
            continue

        onset = float(interval["xmin"])
        offset = float(interval["xmax"])
        # duration comes from the alignment boundaries themselves, in seconds
        if offset <= onset:
            warnings.warn(f"Non-positive duration in {textgrid_path.name} for {phoneme}")
            continue

        rows.append(
            {
                "speaker_id": speaker_id,
                "sentence_id": sentence_id,
                "repetition": repetition,
                "phoneme_raw": raw_phoneme,
                "phoneme": phoneme,
                "onset": onset,
                "offset": offset,
                "duration_ms": round((offset - onset) * 1000.0, 3),
                "l1_status": speaker_meta["l1_status"],
                "gender": speaker_meta["gender"],
            }
        )

    return rows


def main() -> None:
    """Parse the full corpus unless the output already exists."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    raw_params = load_params(Path("params.yaml"))
    params = resolve_value(raw_params, raw_params)
    output_path = Path(params["paths"]["phoneme_tokens_csv"])

    if output_path.exists() and not args.overwrite:
        print(f"Skipping parse_corpus because {output_path} already exists")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = read_metadata(params)
    speaker_root = Path(params["paths"]["speaker_root"])
    textgrid_suffix = params["parse_corpus"]["textgrid_suffix"]
    # one speaker folder per subdirectory, one recording per TextGrid inside it
    textgrids = sorted(speaker_root.glob(f"*/*{textgrid_suffix}"))
    rows: list[dict[str, Any]] = []

    for textgrid_path in textgrids:
        try:
            rows.extend(iter_token_rows(textgrid_path, metadata, params))
        except ValueError as error:
            warnings.warn(str(error))
        except Exception as error:
            warnings.warn(f"Unexpected error for {textgrid_path.name}: {error}")

    frame = pd.DataFrame(
        rows,
        columns=[
            "speaker_id",
            "sentence_id",
            "repetition",
            "phoneme_raw",
            "phoneme",
            "onset",
            "offset",
            "duration_ms",
            "l1_status",
            "gender",
        ],
    )
    frame.to_csv(output_path, index=False)

    total_tokens = len(frame)
    speaker_count = frame["speaker_id"].nunique() if not frame.empty else 0
    phoneme_count = frame["phoneme"].nunique() if not frame.empty else 0
    print(f"Wrote {output_path}")
    print(f"Total tokens: {total_tokens}")
    print(f"Speakers: {speaker_count}")
    print(f"Unique phonemes: {phoneme_count}")


if __name__ == "__main__":
    main()
