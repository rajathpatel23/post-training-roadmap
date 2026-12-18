"""HuggingFace causal LM policy with Search-R1-style stop strings.

Generates until </search> or </answer> (or EOS / max_new_tokens). The returned
string is only the *new* action text; the rollout loop appends it and, on
</search>, inserts an environment <information> block before the next act().
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from .protocol import ANSWER_CLOSE, SEARCH_CLOSE, make_prompt

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_STOP_STRINGS = (
    SEARCH_CLOSE,
    ANSWER_CLOSE,
    SEARCH_CLOSE + "\n",
    ANSWER_CLOSE + "\n",
)


class StopOnStrings(StoppingCriteria):
    """Stop when the generated suffix matches any target token-id sequence."""

    def __init__(self, tokenizer: Any, stop_strings: tuple[str, ...] = DEFAULT_STOP_STRINGS):
        self.target_ids = [
            tokenizer.encode(s, add_special_tokens=False) for s in stop_strings
        ]
        self.target_lengths = [len(ids) for ids in self.target_ids]
        if not self.target_lengths:
            raise ValueError("stop_strings must be non-empty")

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor, **kwargs) -> bool:
        min_len = min(self.target_lengths)
        if input_ids.shape[1] < min_len:
            return False
        for target, length in zip(self.target_ids, self.target_lengths, strict=True):
            target_t = torch.as_tensor(target, device=input_ids.device)
            if torch.equal(input_ids[0, -length:], target_t):
                return True
        return False


def resolve_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class HFModelPolicy:
    """Interleaved generate-and-stop policy over a local HF causal LM."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        device: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        model_name: str = DEFAULT_MODEL_NAME,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.model_name = model_name
        self._stopping = StoppingCriteriaList(
            [StopOnStrings(tokenizer, DEFAULT_STOP_STRINGS)]
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        device: str | None = None,
        local_files_only: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        adapter_path: str | None = None,
    ) -> HFModelPolicy:
        device = device or resolve_device()
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            local_files_only=local_files_only,
            dtype=dtype,
        )
        if adapter_path is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path)
        model.to(device)
        model.eval()
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        return cls(
            model,
            tokenizer,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            model_name=model_name,
        )

    def initial_prompt(self, question: str) -> str:
        """User instruction, optionally wrapped with the tokenizer chat template."""
        raw = make_prompt(question)
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": raw}],
                add_generation_prompt=True,
                tokenize=False,
            )
        return raw

    @torch.inference_mode()
    def act(self, transcript_text: str) -> str:
        input_ids = self.tokenizer.encode(transcript_text, return_tensors="pt").to(
            self.device
        )
        do_sample = self.temperature > 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "stopping_criteria": self._stopping,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
            # Avoid checkpoint defaults truncating the behavior distribution.
            gen_kwargs["top_k"] = 0
            gen_kwargs["top_p"] = 1.0

        output_ids = self.model.generate(input_ids, **gen_kwargs)
        new_ids = output_ids[0, input_ids.shape[1] :]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        # Keep trailing stop tags; strip only extreme whitespace from ends.
        return text if text.endswith("\n") else (text + "\n" if text else text)
