import gc
import logging
import signal
import tarfile
import threading
import time
from io import BytesIO
from typing import Any, Callable, Iterator, Optional

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

_RETRYABLE = (tarfile.ReadError, ConnectionError, TimeoutError, OSError, EOFError)


def vision_transform() -> T.Compose:
    # resize 256, center-crop 224, ImageNet normalization (all subject models)
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype).view(3, 1, 1)
    image = (tensor.detach().cpu() * std + mean).clamp(0.0, 1.0)
    return Image.fromarray((image.permute(1, 2, 0).numpy() * 255.0).astype("uint8"))


class _StallAlarm:
    # raises in the main thread when no row arrives from the HF stream for `timeout_s`

    def __init__(self, timeout_s: float) -> None:
        self.timeout_s = float(timeout_s)
        self.enabled = threading.current_thread() is threading.main_thread()
        self._armed = False
        self._deadline: Optional[float] = None
        self._stop = threading.Event()
        if not self.enabled:
            return
        self._main_ident = threading.get_ident()
        self._prev_handler = signal.signal(signal.SIGALRM, self._fire)
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        while not self._stop.wait(min(1.0, self.timeout_s / 5)):
            if self._deadline is not None and time.monotonic() >= self._deadline:
                self._deadline = time.monotonic() + self.timeout_s
                signal.pthread_kill(self._main_ident, signal.SIGALRM)

    def _fire(self, signum, frame):
        if self._armed:
            raise TimeoutError(f"no row from the HF stream for {self.timeout_s:.0f}s")

    def call(self, fn: Callable, *args: Any) -> Any:
        if not self.enabled:
            return fn(*args)
        self._armed = True
        self._deadline = time.monotonic() + self.timeout_s
        try:
            return fn(*args)
        finally:
            self._deadline = None
            self._armed = False

    def close(self) -> None:
        if self.enabled:
            self._stop.set()
            signal.signal(signal.SIGALRM, self._prev_handler or signal.SIG_DFL)


def _reset_hf_http_state() -> None:
    try:
        from huggingface_hub import HfFileSystem
        HfFileSystem.clear_instance_cache()
    except Exception:
        pass
    try:
        from huggingface_hub import utils as hf_utils
        close = getattr(hf_utils, "close_session", None) or getattr(hf_utils, "reset_sessions", None)
        if close is not None:
            close()
    except Exception:
        pass


class HFImageStream(IterableDataset):
    """Shuffled HF image stream; yields (image, -1). Resumes from the saved stream state on read errors."""

    def __init__(
        self,
        hf_repo: str,
        hf_revision: str,
        hf_split: str = "train",
        image_column: str = "webp",
        shuffle_buffer: int = 10_000,
        seed: int = 42,
        take_n: Optional[int] = None,
        transform: Optional[Callable] = None,
        max_retries: int = 20,
        retry_backoff_s: float = 10.0,
        stall_timeout_s: float = 600.0,
        **_ignored: Any,
    ):
        super().__init__()
        self.hf_repo, self.hf_revision, self.hf_split = hf_repo, hf_revision, hf_split
        self.image_column = image_column
        self.shuffle_buffer = int(shuffle_buffer) if shuffle_buffer else 0
        self.seed = int(seed)
        self.take_n = int(take_n) if take_n else None
        self.transform = transform
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self.stall_timeout_s = float(stall_timeout_s)

    def _build(self):
        from datasets import load_dataset

        ds = load_dataset(self.hf_repo, split=self.hf_split, streaming=True, revision=self.hf_revision)
        if self.shuffle_buffer > 0:
            # one shared seed for all workers, so the workers partition the shards
            ds = ds.shuffle(seed=self.seed, buffer_size=self.shuffle_buffer)
        if self.take_n is not None:
            ds = ds.take(self.take_n)
        return ds

    @staticmethod
    def _to_pil(raw: Any) -> Image.Image:
        if hasattr(raw, "convert"):
            return raw.convert("RGB")
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return Image.open(BytesIO(bytes(raw))).convert("RGB")
        if isinstance(raw, dict) and raw.get("bytes") is not None:
            return Image.open(BytesIO(raw["bytes"])).convert("RGB")
        raise TypeError(f"Unsupported image type: {type(raw).__name__}")

    def __iter__(self) -> Iterator[tuple[Any, int]]:
        worker = get_worker_info()
        tag = f"worker {worker.id}/{worker.num_workers}" if worker is not None else "main"
        consumed = emitted = attempt = 0
        state: Optional[dict] = None
        seen: set[int] = set()
        alarm = _StallAlarm(self.stall_timeout_s)
        try:
            while True:
                try:
                    if consumed > 0:
                        logging.warning("Stream %s resuming at row %d from saved state", tag, consumed)
                    ds = alarm.call(self._build)
                    if state is not None:
                        ds.load_state_dict(state)
                    it = iter(ds)
                    while True:
                        try:
                            item = alarm.call(next, it)
                        except StopIteration:
                            return
                        consumed += 1
                        state = ds.state_dict()
                        key = item.get("__key__")
                        if key is not None:
                            # skip rows a resume streams a second time
                            h = hash((key, item.get("__url__")))
                            if h in seen:
                                continue
                            seen.add(h)
                        raw = item.get(self.image_column)
                        if raw is None:
                            continue
                        try:
                            image = self._to_pil(raw)
                        except Exception:
                            continue
                        yield (self.transform(image) if self.transform else image), -1
                        emitted += 1
                        attempt = 0
                except _RETRYABLE as err:
                    attempt += 1
                    if attempt > self.max_retries:
                        raise
                    backoff = min(self.retry_backoff_s * attempt, 120.0)
                    logging.warning("Stream %s read error (retry %d in %.0fs): %r", tag, attempt, backoff, err)
                    it = ds = None
                    gc.collect()
                    _reset_hf_http_state()
                    time.sleep(backoff)
        finally:
            alarm.close()
            logging.info("Stream %s done: %d rows read, %d images emitted", tag, consumed, emitted)


def _pil_collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def stream_loader(stream_cfg: dict, transform: Optional[Callable] = None) -> DataLoader:
    """DataLoader over the probing stream: tensors with `transform`, PIL images without."""
    ds = HFImageStream(transform=transform, **stream_cfg)
    return DataLoader(
        ds,
        batch_size=int(stream_cfg.get("batch_size", 64)),
        num_workers=int(stream_cfg.get("num_workers", 8)),
        collate_fn=None if transform is not None else _pil_collate,
    )


def iter_control_images(cfg: dict) -> Iterator[Image.Image]:
    """Control images: the full validation split, or `n_control` class-balanced images if `balanced`."""
    from datasets import load_dataset

    n_control = int(cfg["n_control"])
    balanced = bool(cfg.get("balanced", False))
    ds = load_dataset(cfg["hf_repo"], revision=cfg["hf_revision"], split=cfg["hf_split"], streaming=True)
    if balanced:
        ds = ds.shuffle(seed=int(cfg.get("seed", 42)), buffer_size=int(cfg.get("shuffle_buffer", 5000)))
    n, seen = 0, set()
    for item in ds:
        img = item.get(cfg.get("image_column", "image"))
        if img is None:
            continue
        label = item.get(cfg.get("label_column", "label"))
        if balanced and label is not None and label in seen:
            continue
        yield img.convert("RGB") if hasattr(img, "convert") else img
        n += 1
        if label is not None:
            seen.add(int(label))
        if n >= n_control:
            return
    msg = f"Control set yielded {n} of {n_control} images."
    if not balanced:
        raise RuntimeError(msg)
    logging.warning(msg)
