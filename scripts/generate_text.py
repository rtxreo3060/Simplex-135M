"""Interactive or single-prompt text generation and multi-turn chat using KV caching."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import tiktoken
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from slm.chat import format_chat_prompt, strip_trailing_eot
from slm.configuration import LanguageModelConfiguration
from slm.transformer import SmallLanguageModel


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate text or chat with SmallLanguageModel.")
    parser.add_argument("--config", type=Path, default=Path("configs/architecture_760m.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to trained .pt file.")
    parser.add_argument("--encoding", type=str, default="gpt2", help="tiktoken encoding name.")
    parser.add_argument("--prompt", type=str, default=None, help="Optional single prompt.")
    parser.add_argument("--chat", action="store_true", help="Enable multi-turn <|user|>/<|assistant|> chat mode.")
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="You are Simplex, a helpful and concise AI assistant.",
        help="Optional system instruction used in --chat mode.",
    )
    parser.add_argument("--maximum-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    return parser.parse_args()


def decode_reply(
    model: SmallLanguageModel,
    prompt_ids: list[int],
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    maximum_new_tokens: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float = 1.05,
) -> str:
    """Generate completion tokens and strip trailing end-of-text tokens."""
    max_prompt_len = max(1, model.configuration.maximum_sequence_length - maximum_new_tokens)
    if len(prompt_ids) > max_prompt_len:
        prompt_ids = prompt_ids[-max_prompt_len:]

    input_tensor = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)
    output_tensor = model.generate(
        input_tensor,
        maximum_new_tokens=maximum_new_tokens,
        temperature=temperature,
        top_k=top_k,
        end_of_sequence_token_id=tokenizer.eot_token,
        repetition_penalty=repetition_penalty,
    )
    completion_ids = strip_trailing_eot(
        output_tensor[0, len(prompt_ids) :].tolist(), tokenizer.eot_token
    )
    return tokenizer.decode(completion_ids).strip()


def run_chat_loop(
    model: SmallLanguageModel,
    tokenizer: tiktoken.Encoding,
    device: torch.device,
    arguments: argparse.Namespace,
) -> None:
    """Run a multi-turn interactive chat session."""
    history: list[dict[str, str]] = []
    if arguments.system_prompt:
        history.append({"role": "system", "content": arguments.system_prompt})

    if arguments.prompt is not None:
        history.append({"role": "user", "content": arguments.prompt})
        prompt_ids = format_chat_prompt(history, tokenizer)
        print(
            decode_reply(
                model,
                prompt_ids,
                tokenizer,
                device,
                arguments.maximum_new_tokens,
                arguments.temperature,
                arguments.top_k,
                arguments.repetition_penalty,
            )
        )
        return

    print(
        f"Chat ready ({model.count_parameters():,} params on {device}). "
        "Type 'reset' to clear history or 'quit' to exit."
    )
    while True:
        try:
            user_text = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.lower() in {"quit", "exit"}:
            break
        if user_text.lower() == "reset":
            history = [{"role": "system", "content": arguments.system_prompt}] if arguments.system_prompt else []
            print("Conversation history cleared.")
            continue
        if not user_text:
            continue

        history.append({"role": "user", "content": user_text})
        prompt_ids = format_chat_prompt(history, tokenizer)
        reply = decode_reply(
            model,
            prompt_ids,
            tokenizer,
            device,
            arguments.maximum_new_tokens,
            arguments.temperature,
            arguments.top_k,
            arguments.repetition_penalty,
        )
        history.append({"role": "assistant", "content": reply})
        print(f"Assistant> {reply}")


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

    tokenizer = tiktoken.get_encoding(arguments.encoding)

    if arguments.chat:
        run_chat_loop(model, tokenizer, device, arguments)
        return

    if arguments.prompt is not None:
        prompt_ids = tokenizer.encode_ordinary(arguments.prompt)
        print(
            decode_reply(
                model,
                prompt_ids,
                tokenizer,
                device,
                arguments.maximum_new_tokens,
                arguments.temperature,
                arguments.top_k,
                arguments.repetition_penalty,
            )
        )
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
        prompt_ids = tokenizer.encode_ordinary(user_prompt)
        print(
            f"Model> {decode_reply(model, prompt_ids, tokenizer, device, arguments.maximum_new_tokens, arguments.temperature, arguments.top_k, arguments.repetition_penalty)}"
        )


if __name__ == "__main__":
    main()
