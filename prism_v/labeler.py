import logging
import re
from typing import Any

import torch
from PIL import Image

_PREFIX_RE = re.compile(r"^\s*(?:\d+[.)]\s*|[-*]\s*|concept\s*[:\-]\s*|answer\s*[:\-]\s*)", re.IGNORECASE)
_QUOTES = "\"'`“”‘’"
_TRAILING_RE = re.compile(r"[\s.,;:!?]+$")
_NO_THINKING = "{% set enable_thinking = false %}\n"


def clean_label(raw: str, max_words: int) -> str:
    """First non-empty line without list marker, 'Concept:', quotes and trailing punctuation; word cap."""
    line = next((ln for ln in raw.splitlines() if ln.strip()), "").strip()
    line = _PREFIX_RE.sub("", line).strip(_QUOTES).strip()
    line = re.sub(r"\s+", " ", _TRAILING_RE.sub("", line)).strip()
    return " ".join(line.split()[:max_words])


class QwenLabeler:
    """Qwen3.5-9B, greedy decoding, thinking disabled; one call per cluster with its images and the prompt."""

    def __init__(self, hf_repo: str, hf_revision: str, max_new_tokens: int, max_words: int, device: str):
        self.hf_repo, self.hf_revision = hf_repo, hf_revision
        self.max_new_tokens, self.max_words, self.device = max_new_tokens, max_words, device
        self._model = self._processor = None

    def _load(self) -> None:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        logging.info("Loading %s @ %s", self.hf_repo, self.hf_revision[:12])
        self._processor = AutoProcessor.from_pretrained(self.hf_repo, revision=self.hf_revision, trust_remote_code=True)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.hf_repo, revision=self.hf_revision, dtype=torch.bfloat16, trust_remote_code=True,
        ).eval().to(self.device)
        template = getattr(self._processor, "chat_template", None) or self._processor.tokenizer.chat_template
        # thinking is switched off inside the chat template (the processor ignores the kwarg)
        self._template = template if "{% set enable_thinking" in template else _NO_THINKING + template

    @torch.inference_mode()
    def label(self, images: list[Image.Image], system: str, user_template: str) -> tuple[str, str]:
        if self._model is None:
            self._load()
        content: list[dict[str, Any]] = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": user_template.format(n=len(images))})
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        inputs = self._processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", chat_template=self._template,
        ).to(self.device)
        out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        raw = self._processor.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()
        answer = re.sub(r"<think>.*?</think>\s*", "", raw, flags=re.DOTALL)
        answer = answer.rsplit("</think>", 1)[-1].strip()
        return clean_label(answer, self.max_words), raw
