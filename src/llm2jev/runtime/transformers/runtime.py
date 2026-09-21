from __future__ import annotations

from collections.abc import Sequence
import inspect
from pathlib import Path
from typing import Any, cast

from ...core.response import Usage
from ...contracts import BinaryScores, BinaryLabels, ChatPrompt, ModelIdentity
from ..lifecycle import RuntimeLifecycle
from .tokenization import _apply_chat_template, _single_token_id


class TransformersRuntime:
    """Prefill-only binary scorer backed by a Transformers causal language model."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | None = None,
        dtype: str = "auto",
        yes_label: str = "yes",
        no_label: str = "no",
        batch_size: int = 8,
        enable_thinking: bool = False,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "TransformersRuntime requires the 'transformers' and 'torch' packages"
            ) from error

        self._torch = torch
        self.model_path = str(model_path)
        self.identity = ModelIdentity(name=self.model_path)
        self.labels = BinaryLabels(yes=yes_label, no=no_label)
        self.batch_size = batch_size
        self.enable_thinking = enable_thinking
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
        )
        # Forward-only scoring reads each row's final real token. Right padding
        # keeps absolute token positions independent of the other batch members.
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("tokenizer must define a pad token or an EOS token")
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.yes_token_id = _single_token_id(
            self.tokenizer, yes_label, "yes_label",
        )
        self.no_token_id = _single_token_id(
            self.tokenizer, no_label, "no_label",
        )
        if self.yes_token_id == self.no_token_id:
            raise ValueError("yes_label and no_label must encode to different tokens")

        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_kwargs: dict[str, Any] = {"local_files_only": True, "torch_dtype": "auto"}
        if dtype != "auto":
            try:
                model_kwargs["torch_dtype"] = getattr(torch, dtype)
                if not isinstance(model_kwargs["torch_dtype"], torch.dtype):
                    raise ValueError(f"unsupported dtype: {dtype}")
            except AttributeError as error:
                raise ValueError(f"unsupported dtype: {dtype}") from error

        # Concrete model classes have architecture-specific forward signatures.
        self.model: Any = cast(Any, AutoModelForCausalLM).from_pretrained(
            self.model_path,
            **model_kwargs,
        )
        self.model.to(selected_device)
        self.model.eval()
        self._supports_logit_selection = "logits_to_keep" in inspect.signature(
            self.model.forward,
        ).parameters
        self.device = selected_device
        self._lifecycle = RuntimeLifecycle()

    def score(
        self,
        *,
        model: str,
        prompts: Sequence[ChatPrompt],
    ) -> BinaryScores:
        with self._lifecycle.operation():
            del model  # The loaded model path is fixed when the runtime is constructed.
            prompt_values = tuple(prompts)
            if not prompt_values:
                raise ValueError("prompts must not be empty")

            yes_probabilities: list[float] = []
            input_tokens = 0
            for start in range(0, len(prompt_values), self.batch_size):
                batch = prompt_values[start : start + self.batch_size]
                rendered = [
                    _apply_chat_template(
                        self.tokenizer,
                        prompt,
                        enable_thinking=self.enable_thinking,
                    )
                    for prompt in batch
                ]
                encoded = self.tokenizer(
                    rendered,
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                input_tokens += int(encoded["attention_mask"].sum().item())
                model_inputs = {
                    name: tensor.to(self.device)
                    for name, tensor in encoded.items()
                    if name in {"input_ids", "attention_mask", "token_type_ids"}
                }

                last_positions = self._last_token_positions(model_inputs["attention_mask"])
                forward_options: dict[str, Any] = {"use_cache": False}
                if self._supports_logit_selection:
                    # Native causal-LM selection avoids projecting every input
                    # position over the vocabulary. Retain all row endpoints.
                    offset = int(last_positions.min().item())
                    forward_options["logits_to_keep"] = (
                        model_inputs["input_ids"].shape[1] - offset
                    )
                    last_positions = last_positions - offset
                with self._torch.inference_mode():
                    logits = self.model(**model_inputs, **forward_options).logits

                batch_indices = self._torch.arange(logits.shape[0], device=logits.device)
                next_token_logits = logits[batch_indices, last_positions]
                binary_logits = next_token_logits[:, [self.no_token_id, self.yes_token_id]]
                probabilities = self._torch.softmax(binary_logits.float(), dim=-1)[:, 1]
                yes_probabilities.extend(probabilities.cpu().tolist())

            return BinaryScores(
                yes_probabilities=yes_probabilities,
                usage=Usage(input_tokens=input_tokens, output_tokens=0),
            )

    def _last_token_positions(self, attention_mask: Any) -> Any:
        positions = self._torch.arange(
            attention_mask.shape[1],
            device=attention_mask.device,
        ).expand_as(attention_mask)
        return positions.masked_fill(attention_mask == 0, -1).max(dim=1).values

    def close(self) -> None:
        """Release this runtime's model references after active scoring finishes."""
        def release() -> None:
            self.model = None
        self._lifecycle.close(release)

    def __enter__(self) -> TransformersRuntime:
        with self._lifecycle.operation():
            return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
