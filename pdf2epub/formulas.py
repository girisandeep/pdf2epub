"""Standalone formula recognition: equation image → LaTeX.

Uses CodeFormulaV2 (via transformers) or UniMERNet ONNX when available,
allowing --mathml to work without the full --ml Docling layout pipeline.

Install one of:
  pip install transformers torch   (CodeFormulaV2, 0.3B params)
  pip install unimernet-onnx       (UniMERNet tiny, pure ONNX, no torch)
"""
from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import ImageItem

log = logging.getLogger("pdf2epub")

_FORMULA_PROMPT = "<formula>"


class FormulaRecognizer:
    """Recognize LaTeX from equation images."""

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._backend: str | None = None
        self._available: bool | None = None

    @property
    def available(self) -> bool:
        if self._available is None:
            self._available = self._detect_backend()
        return self._available

    def _detect_backend(self) -> bool:
        try:
            from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: F401
            import torch  # noqa: F401
            self._backend = "codeformula"
            return True
        except ImportError:
            pass
        for pkg in ("unimernet_onnx", "pure_onnx_unimernet"):
            try:
                __import__(pkg)
                self._backend = "unimernet"
                return True
            except ImportError:
                pass
        return False

    def _load(self):
        if self._model is not None:
            return
        if self._backend == "codeformula":
            self._load_codeformula()
        elif self._backend == "unimernet":
            self._load_unimernet()

    def _load_codeformula(self):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        repo = "docling-project/CodeFormulaV2"
        dtype = torch.float32 if not torch.backends.mps.is_available() else torch.float16
        if torch.cuda.is_available():
            dtype = torch.bfloat16
        self._processor = AutoProcessor.from_pretrained(repo)
        self._model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype=dtype)
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self._model.to(device).eval()
        self._device = device
        log.info("CodeFormulaV2 formula recognizer loaded on %s", device)

    def _load_unimernet(self):
        try:
            from unimernet_onnx import OnnxUnimerNet
        except ImportError:
            from pure_onnx_unimernet import OnnxUnimerNet
        import os
        artifacts = os.path.join(os.path.expanduser("~"), ".cache", "pdf2epub", "formulas", "unimernet_tiny")
        os.makedirs(artifacts, exist_ok=True)
        self._model = OnnxUnimerNet(artifacts_dir=artifacts)
        log.info("UniMERNet ONNX formula recognizer loaded")

    def recognize(self, image_data: bytes) -> str:
        """Return LaTeX string for a PNG/JPEG equation image, or '' on failure."""
        if not self.available:
            return ""
        try:
            from PIL import Image
        except ImportError:
            return ""
        try:
            self._load()
            img = Image.open(io.BytesIO(image_data)).convert("RGB")
            if self._backend == "codeformula":
                return self._recognize_codeformula(img)
            else:
                return self._recognize_unimernet(img)
        except Exception as e:
            log.debug("Formula recognition failed: %s", e)
            return ""

    def _recognize_codeformula(self, img) -> str:
        import re
        import torch
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": _FORMULA_PROMPT}]}]
        text = self._processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._processor(images=img, text=text, return_tensors="pt").to(self._device)
        with torch.no_grad():
            generated = self._model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        result = self._processor.batch_decode(generated[:, prompt_len:], skip_special_tokens=False)[0]
        for stop in ("</formula>", "</doctag>", "<end_of_utterance>"):
            if stop in result:
                result = result[:result.index(stop)]
        result = re.sub(r"<loc_\d+>", "", result)
        return result.strip()

    def _recognize_unimernet(self, img) -> str:
        result = self._model.predict(img)
        if isinstance(result, dict):
            return result.get("latex", "")
        return str(result) if result else ""

    def recognize_images(self, images: list[ImageItem]) -> None:
        """Attach LaTeX to equation ImageItems that don't already have it."""
        if not self.available:
            return
        for img in images:
            if img.kind == "equation" and not img.latex and img.data:
                latex = self.recognize(img.data)
                if latex:
                    img.latex = latex
