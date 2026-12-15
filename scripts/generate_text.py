"""Interactive or single-prompt text generation using KV caching and OpenAI tiktoken."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tiktoken
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from slm.configuration import LanguageModelConfiguration
from slm.transformer import SmallLanguageModel


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text from a trained SmallLanguageModel.")
    parser.add_argument("--config", type=Path, default=Path("configs/architecture_760m.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained .pt file.")
    parser.add_argument("--encoding", type=str, default="gpt2", help="tiktoken encoding name.")
    parser.add_argument("--prompt", type=str, default=None, help="Optional single prompt.")
    parser.add_argument("--maximum-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    compute_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    model_config = LanguageModelConfiguration.from_yaml(arguments.config)
    model = SmallLanguageModel(model_config).to(device=device, dtype=compute_dtype).eval()

    if arguments.checkpoint is not None:
        checkpoint_data = torch.load(arguments.checkpoint, map_location=device, weights_only=True)
        state_dict = checkpoint_data.get("model_state_dict", checkpoint_data)
        model.load_state_dict(state_dict)
    else:
        print("Notice: Running with untrained weights (no --checkpoint supplied).")

    tokenizer_encoding = tiktoken.get_encoding(arguments.encoding)

    def generate_response(prompt_text: str) -> str:
        prompt_ids = tokenizer_encoding.encode_ordinary(prompt_text)
        input_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
        output_tensor = model.generate(
            input_tensor,
            maximum_new_tokens=arguments.maximum_new_tokens,
            temperature=arguments.temperature,
            top_k=arguments.top_k,
            end_of_sequence_token_id=tokenizer_encoding.eot_token,
        )
        completion_ids = output_tensor[0, len(prompt_ids) :].tolist()
        return tokenizer_encoding.decode(completion_ids)

    if arguments.prompt is not None:
        print(generate_response(arguments.prompt))
        return

    print(f"Interactive terminal ready ({model.count_parameters():,} params on {device}). Type 'quit' to exit.")
    while True:
        try:
            user_prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_prompt.lower() in {"quit", "exit"}:
            break
        if not user_prompt:
            continue
        print(f"Model> {generate_response(user_prompt)}")


if __name__ == "__main__":
    main()
