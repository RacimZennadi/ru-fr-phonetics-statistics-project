from __future__ import annotations

"""Extract pooled Whisper encoder embeddings for each phoneme token."""

from pathlib import Path

import torch
from transformers import AutoFeatureExtractor, WhisperModel

from neural_utils import empty_cache, load_params, parse_args, resolve_value, run_extraction


HIDDEN_SIZE = 1024
FRAME_RATE = 50.0
SAMPLE_RATE = 16000


def main() -> None:
    args = parse_args()
    raw_params = load_params(Path("params.yaml"))
    params = resolve_value(raw_params, raw_params)
    config = params["extract_neural_whisper"]
    model_name = str(config["model_name"])
    output_path = Path(params["paths"]["whisper_npz"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = WhisperModel.from_pretrained(model_name).to(device)
    model.eval()

    layer_list = sorted(
        {args.layer} if args.layer is not None else
        {int(layer) for values in config["layer_sets"].values() for layer in values}
    )

    def infer_hidden_states(audio: torch.Tensor) -> dict[int, torch.Tensor]:
        inputs = feature_extractor(
            audio.cpu().numpy(),
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        input_features = inputs["input_features"].to(device)
        with torch.no_grad():
            outputs = model.encoder(
                input_features=input_features,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden_states = {
            layer: outputs.hidden_states[layer][0]
            for layer in layer_list
        }
        del outputs
        del input_features
        empty_cache()
        return hidden_states

    run_extraction(
        params=params,
        model_name=model_name,
        output_path=output_path,
        layer_sets=config["layer_sets"],
        hidden_size=HIDDEN_SIZE,
        frame_rate=FRAME_RATE,
        sample_rate=SAMPLE_RATE,
        infer_hidden_states=infer_hidden_states,
        args=args,
    )


if __name__ == "__main__":
    main()
