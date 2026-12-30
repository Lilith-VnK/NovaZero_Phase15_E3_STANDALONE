"""NovaZero Phase 15: feature extraction for the shared-perspective hybrid layouts.

Must match experimental/phase15/engine/nnue.hpp exactly:
  layout legacy (1728): persp-split base + king-region features (Phase 13/14 format)
  layout shared (864):  base (own/opp x piece 6) x 64 + king-region 8 x 12, weights shared
  layout shared_mirror (864): the same, horizontally mirrored when the perspective king
                              (after the colour flip) stands on files e-h.

Each row has 64 int32 slots (2 features per piece), padded with in_size.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FEAT_CACHE = ROOT / "artifacts/phase15/features"
MAX_PIECES = 32
WIDTH = 64

SHARED_IN = 12 * 64 + 8 * 12  # 864
LEGACY_IN = 2 * 12 * 64 + 2 * 8 * 12  # 1728

LAYOUT_IDS = {"legacy": 0, "shared": 1, "shared_mirror": 2}


def king_bucket(king_sq_post: int) -> int:
    f = king_sq_post & 7
    r = king_sq_post >> 3
    return (4 if r >= 4 else 0) + (f if f < 4 else 7 - f)


def _shared_row(board: chess.Board, mirror: bool, in_size: int) -> list[int]:
    persp = 0 if board.turn == chess.WHITE else 1
    ksq_real = board.king(chess.WHITE if persp == 0 else chess.BLACK)
    ksq = ksq_real if persp == 0 else (ksq_real ^ 56)
    flip = mirror and ((ksq & 7) >= 4)
    kb = king_bucket(ksq)
    feats = []
    for sq, pc in board.piece_map().items():
        pt = pc.piece_type - 1  # pawn=0 .. king=5, same order as the C++ engine
        own = 0 if (pc.color == chess.WHITE) == (persp == 0) else 1
        s = sq if persp == 0 else (sq ^ 56)
        if flip:
            s ^= 7
        feats.append((own * 6 + pt) * 64 + s)
        feats.append(768 + kb * 12 + (own * 6 + pt))
    while len(feats) < WIDTH:
        feats.append(in_size)
    return feats


def _legacy_row(board: chess.Board, in_size: int) -> list[int]:
    persp = 0 if board.turn == chess.WHITE else 1
    ksq_real = board.king(chess.WHITE if persp == 0 else chess.BLACK)
    feats = []
    for sq, pc in board.piece_map().items():
        pt = pc.piece_type - 1
        own = 0 if (pc.color == chess.WHITE) == (persp == 0) else 1
        s = sq if persp == 0 else (sq ^ 56)
        feats.append(persp * 768 + (own * 6 + pt) * 64 + s)
        feats.append(2 * 12 * 64 + persp * 96 + king_bucket(ksq_real if persp == 0 else (ksq_real ^ 56)) * 12 + (own * 6 + pt))
    while len(feats) < WIDTH:
        feats.append(in_size)
    return feats


def _decode_fen(f) -> str:
    if isinstance(f, bytes):
        return f.decode("utf-8")
    return str(f)


def _extract_shared_chunk(fens) -> tuple[np.ndarray, np.ndarray]:
    n = len(fens)
    a = np.full((n, WIDTH), SHARED_IN, dtype=np.int16)
    b = np.full((n, WIDTH), SHARED_IN, dtype=np.int16)
    for i, f in enumerate(fens):
        board = chess.Board(_decode_fen(f))
        a[i, :] = _shared_row(board, False, SHARED_IN)
        b[i, :] = _shared_row(board, True, SHARED_IN)
    return a, b


def extract_shared(fens, workers: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Returns (shared, shared_mirror) int32 arrays of shape (n, 64)."""
    fens = list(fens)
    n = len(fens)
    chunks = [(i, min(n, i + 20000)) for i in range(0, n, 20000)]
    args = [fens[s:e] for s, e in chunks]
    if workers > 1 and n > 40000:
        with mp.Pool(workers) as pool:
            parts = pool.map(_extract_shared_chunk, args)
    else:
        parts = [_extract_shared_chunk(a) for a in args]
    a = np.concatenate([p[0] for p in parts], axis=0).astype(np.int32)
    b = np.concatenate([p[1] for p in parts], axis=0).astype(np.int32)
    return a, b


def extract_legacy(fens) -> np.ndarray:
    n = len(fens)
    out = np.full((n, WIDTH), LEGACY_IN, dtype=np.int32)
    for i, f in enumerate(fens):
        out[i, :] = _legacy_row(chess.Board(_decode_fen(f)), LEGACY_IN)
    return out


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()



EXTRACTOR_VERSION = 2

def _cache_valid(array_path: Path, meta_path: Path, *, source_sha: str,
                 layout: str, rows: int, in_size: int) -> bool:
    if not array_path.is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text())
        arr = np.load(array_path, mmap_mode="r", allow_pickle=False)
        return (
            meta.get("source_sha256") == source_sha
            and meta.get("layout") == layout
            and meta.get("rows") == rows
            and meta.get("width") == WIDTH
            and meta.get("in_size") == in_size
            and meta.get("extractor_version") == EXTRACTOR_VERSION
            and arr.shape == (rows, WIDTH)
            and arr.dtype == np.dtype(np.int32)
        )
    except Exception:
        return False


def _save_cache(array_path: Path, meta_path: Path, array: np.ndarray,
                *, source_sha: str, layout: str, rows: int, in_size: int):
    tmp_array = array_path.with_name(array_path.name + ".tmp")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp")
    with open(tmp_array, "wb") as f:
        np.save(f, np.asarray(array, dtype=np.int32), allow_pickle=False)
    metadata = {
        "layout": layout,
        "rows": rows,
        "source_sha256": source_sha,
        "width": WIDTH,
        "in_size": in_size,
        "extractor_version": EXTRACTOR_VERSION,
    }
    tmp_meta.write_text(json.dumps(metadata, sort_keys=True))
    tmp_array.replace(array_path)
    tmp_meta.replace(meta_path)


def load_shared_features(fens, tag: str, source_path: Path):
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    n = len(fens)
    sha = _sha256_file(source_path)

    p1 = FEAT_CACHE / f"shared_{tag}_n{n}.npy"
    p2 = FEAT_CACHE / f"shared_mirror_{tag}_n{n}.npy"
    m1 = FEAT_CACHE / f"shared_{tag}_n{n}.json"
    m2 = FEAT_CACHE / f"shared_mirror_{tag}_n{n}.json"

    valid1 = _cache_valid(
        p1, m1, source_sha=sha, layout="shared",
        rows=n, in_size=SHARED_IN
    )
    valid2 = _cache_valid(
        p2, m2, source_sha=sha, layout="shared_mirror",
        rows=n, in_size=SHARED_IN
    )

    if valid1 and valid2:
        return (
            np.load(p1, mmap_mode="r", allow_pickle=False),
            np.load(p2, mmap_mode="r", allow_pickle=False),
        )

    a, b = extract_shared(fens)
    _save_cache(
        p1, m1, a, source_sha=sha, layout="shared",
        rows=n, in_size=SHARED_IN
    )
    _save_cache(
        p2, m2, b, source_sha=sha, layout="shared_mirror",
        rows=n, in_size=SHARED_IN
    )
    return a, b


def load_legacy_features(fens, tag: str, source_path: Path):
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    n = len(fens)
    sha = _sha256_file(source_path)

    cache = FEAT_CACHE / f"legacy_{tag}_n{n}.npy"
    meta = FEAT_CACHE / f"legacy_{tag}_n{n}.json"

    if _cache_valid(
        cache, meta, source_sha=sha, layout="legacy",
        rows=n, in_size=LEGACY_IN
    ):
        return np.load(cache, mmap_mode="r", allow_pickle=False)

    x = extract_legacy(fens)
    _save_cache(
        cache, meta, x, source_sha=sha, layout="legacy",
        rows=n, in_size=LEGACY_IN
    )
    return x
