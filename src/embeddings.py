"""One CPU encoder for light text, policy sections, queries and conversation turns."""
from functools import lru_cache
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache(maxsize=1)
def encoder():
    torch.set_num_threads(2)
    local = os.getenv("CARE_EMBED_MODEL")
    if local:
        return SentenceTransformer(local, device="cpu", local_files_only=True)
    return SentenceTransformer(MODEL_ID, revision=REVISION, device="cpu")


def embed(texts):
    result = encoder().encode(list(texts), batch_size=32, normalize_embeddings=True,
                              show_progress_bar=False, convert_to_numpy=True)
    assert result.ndim == 2 and result.shape[1] == 384
    return result


@lru_cache(maxsize=256)
def embed_one(text):
    return np.asarray(embed([text])[0])
