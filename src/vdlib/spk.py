"""Speaker embeddings (ECAPA-TDNN via SpeechBrain, 16 kHz) — lazy imports.

Used by the calibration and filtering scripts on Kaggle. The corpus scripts
expect ``torch``, ``torchaudio`` and ``speechbrain`` to be installed there.
"""

from __future__ import annotations

import numpy as np

_DEFAULT_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"


class EcapaEncoder:
    def __init__(self, device: str = "cuda:0", source: str = _DEFAULT_SOURCE,
                 savedir: str = "./pretrained_models/spkrec-ecapa"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        self.torch = torch
        self.device = device
        self.model = EncoderClassifier.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": device},
        )
        self.model.eval()

    def embed_waveform(self, wav16k: np.ndarray) -> np.ndarray:
        """Embed a mono 16 kHz waveform."""
        torch = self.torch
        with torch.inference_mode():
            wav = torch.from_numpy(np.asarray(wav16k, dtype=np.float32)).unsqueeze(0)
            emb = self.model.encode_batch(wav.to(self.device))
            v = emb.squeeze().detach().float().cpu().numpy()
        n = float(np.linalg.norm(v))
        return (v / max(n, 1e-12)).astype(np.float32)

    def embed_file(self, path: str) -> np.ndarray:
        from .audio import load_audio

        wav, sr = load_audio(path, sr=16000)
        return self.embed_waveform(wav)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def centroid(embeddings: list[np.ndarray]) -> np.ndarray:
    m = np.mean(np.stack([np.asarray(e, dtype=np.float64) for e in embeddings], axis=0), axis=0)
    return (m / max(np.linalg.norm(m), 1e-12)).astype(np.float32)
