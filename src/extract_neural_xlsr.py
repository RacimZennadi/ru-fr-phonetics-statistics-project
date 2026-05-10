from __future__ import annotations

"""Extract pooled XLS-R hidden states for each phoneme token."""

from pathlib import Path

import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from neural_utils import empty_cache, load_params, parse_args, resolve_value, run_extraction


HIDDEN_SIZE = 1024
FRAME_RATE = 50.0
SAMPLE_RATE = 16000


def main() -> None:
    args = parse_args()
    raw_params = load_params(Path("params.yaml"))
    params = resolve_value(raw_params, raw_params)
    config = params["extract_neural_xlsr"]
    model_name = str(config["model_name"])
    output_path = Path(params["paths"]["xlsr_npz"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name).to(device)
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
        input_values = inputs["input_values"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        with torch.no_grad():
            outputs = model(
                input_values=input_values,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )

        hidden_states = {
            layer: outputs.hidden_states[layer][0]
            for layer in layer_list
        }
        del outputs
        del input_values
        if attention_mask is not None:
            del attention_mask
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
