"""Own local model resources and obtain binary support from forward-only tensor execution.
Batches use right padding, select each real prompt endpoint, and condition the yes/no
logits in float32. Native suffix projection is used only when the model declares that
capability; token generation and answer parsing are absent.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import inspect
from pathlib import Path

from ...core.response import Usage
from ...contracts import BinaryScores, BinaryLabels, ChatPrompt, ModelIdentity
from ..lifecycle import RuntimeLifecycle
from .tokenization import render_generation_prefix, resolve_label_token


class TransformersRuntime:
    """Own a local causal model and score candidate label pairs without decoding."""

    # Validate batching and labels before loading local weights, then bind model capability and
    # resource ownership.
    def __init__(
        self,
        model_path: Union[str, Path],
        *,
        device: Optional[str] = None,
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

        self.yes_token_id = resolve_label_token(
            self.tokenizer, yes_label, "yes_label",
        )
        self.no_token_id = resolve_label_token(
            self.tokenizer, no_label, "no_label",
        )
        if self.yes_token_id == self.no_token_id:
            raise ValueError("yes_label and no_label must encode to different tokens")

        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_kwargs: Dict[str, Any] = {"local_files_only": True, "torch_dtype": "auto"}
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

    # Serialize access, split candidate order into bounded batches, and report total input usage
    # with zero decoding.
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

            all_support: List[float] = []
            input_tokens = 0
            for start in range(0, len(prompt_values), self.batch_size):
                support, consumed = self._score_batch(prompt_values[start:start + self.batch_size])
                all_support.extend(support)
                input_tokens += consumed
            return BinaryScores(
                yes_probabilities=all_support,
                usage=Usage(input_tokens=input_tokens, output_tokens=0),
            )

    # Render and tokenize once per batch; transfer accepted tensor fields and count only unpadded
    # input tokens.
    def _score_batch(self, prompts: Sequence[ChatPrompt]) -> Tuple[List[float], int]:
        rendered = [render_generation_prefix(
            self.tokenizer, prompt, enable_thinking=self.enable_thinking,
        ) for prompt in prompts]
        encoded = self.tokenizer(
            rendered, return_tensors="pt", padding=True, add_special_tokens=False,
        )
        consumed = int(encoded["attention_mask"].sum().item())
        inputs = {
            name: tensor.to(self.device)
            for name, tensor in encoded.items()
            if name in {"input_ids", "attention_mask", "token_type_ids"}
        }
        probabilities = self._binary_support(inputs)
        return probabilities.cpu().tolist(), consumed

    # Retain every row endpoint under native suffix projection, disable KV caching, and condition
    # two logits in float32.
    def _binary_support(self, inputs: Dict[str, Any]) -> Any:
        positions = self._row_endpoints(inputs["attention_mask"])
        options: Dict[str, Any] = {"use_cache": False}
        if self._supports_logit_selection:
            offset = int(positions.min().item())
            options["logits_to_keep"] = inputs["input_ids"].shape[1] - offset
            positions = positions - offset
        with self._torch.inference_mode():
            logits = self.model(**inputs, **options).logits
        rows = self._torch.arange(logits.shape[0], device=logits.device)
        endpoints = logits[rows, positions]
        pair = endpoints[:, [self.no_token_id, self.yes_token_id]]
        return self._torch.softmax(pair.float(), dim=-1)[:, 1]

    # Locate final attended positions from the right so padding never supplies the scored token's
    # logits.
    def _row_endpoints(self, attention_mask: Any) -> Any:
        width = attention_mask.shape[1]
        # Searching from the right handles padding independently of token IDs.
        distance_from_end = attention_mask.flip(dims=(1,)).to(self._torch.int64).argmax(dim=1)
        return width - distance_from_end - 1

    # Release owned model references only through the lifecycle gate after active scoring has
    # completed.
    def close(self) -> None:
        """Release this runtime's model references after active scoring finishes."""
        # Drop this runtime's model reference without touching unrelated models or global device
        # caches.
        def release() -> None:
            self.model = None
        self._lifecycle.close(release)

    # Reject reuse of a closed runtime before transferring the existing instance to a context
    # body.
    def __enter__(self) -> TransformersRuntime:
        with self._lifecycle.operation():
            return self

    # Delegate shutdown to the idempotent lifecycle path even when the context body raises.
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
