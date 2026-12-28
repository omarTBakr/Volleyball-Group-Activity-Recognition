"""
Cache the frozen backbone's features for B10's Stage B.

The ResNet never trains in Stage B, so its output depends only on the crop.
Each clip is stored once as float16 ``(V, T, P, 2048)`` features: V = 1 for
validation and test, V = ``train_views`` colour-jittered copies for train.

    python -m utils.cache_features                 # all splits; resumes if interrupted
    python -m utils.cache_features --limit 8       # speed test, writes nothing

Files (one shard per video): ``<cache_dir>/<split>/<video_id>.pt``.

When the frames LMDB exists, the frames the clips use are first copied to
``<cache_dir>/frames`` in LMDB order: one sequential reader is far faster on an
external HDD than many workers opening single JPEGs. Each split is copied while
the previous one is being extracted.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from configs.path_config import BASE_DIR, FRAMES_LMDB_DIR
from utils.load_model_config import build_transforms

SPLITS = ("test", "validation", "train")


# ── Reading the cache ────────────────────────────────────────────────────────


class CachedFeatureDataset(Dataset):
    """Items: ``(features (T, P, D) float16, group_label, team_ids (K,))``.

    ``K ≤ P`` is the number of players that also have a label, the slots
    ``src.data.base_dataset.collate_fn`` marks valid. Shards are memory-mapped.
    With several views, one is drawn at random on every access.
    """

    def __init__(self, cache_dir: Path | str, split: str) -> None:
        root = Path(cache_dir) / split
        if not (root / "done.json").is_file():
            raise FileNotFoundError(
                f"No complete feature cache in {root}. Run `python -m utils.cache_features` first.",
            )
        self.clips: list[dict] = []
        for shard in sorted(root.glob("*.pt"), key=lambda p: int(p.stem)):
            self.clips += torch.load(shard, map_location="cpu", mmap=True, weights_only=True)
        expected = json.loads((root / "done.json").read_text())["clips"]
        if len(self.clips) != expected:
            raise RuntimeError(f"{root}: found {len(self.clips)} clips, expected {expected}.")
        self.labels = torch.tensor([c["label"] for c in self.clips])
        self.num_views = self.clips[0]["features"].shape[0]

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, i: int):
        clip = self.clips[i]
        views = clip["features"]
        v = int(torch.randint(len(views), ())) if len(views) > 1 else 0
        return views[v], clip["label"], clip["teams"]


def collate_features(batch):
    """→ the image loader's team-mode batch ``(feats (B,T,P,D), None, labels (B,),
    masks (B,P), team_ids (B,P))``, padded the same way (team id -1 in padded
    slots). Person labels are not cached: Stage B does not use them."""
    P = max(f.shape[1] for f, _, _ in batch)
    T, _, D = batch[0][0].shape
    feats = torch.zeros(len(batch), T, P, D)
    team_ids = torch.full((len(batch), P), -1, dtype=torch.long)
    masks = torch.zeros(len(batch), P, dtype=torch.bool)
    for i, (f, _, teams) in enumerate(batch):
        feats[i, :, : f.shape[1]] = f
        team_ids[i, : len(teams)] = teams
        masks[i, : len(teams)] = True
    return feats, None, torch.tensor([label for _, label, _ in batch]), masks, team_ids


# ── Building the cache ───────────────────────────────────────────────────────


class _Views:
    """PIL crop → ``(V, 3, H, W)`` uint8: the pipeline up to ToTensor, V times.

    uint8 keeps worker traffic small; ToTensor's /255 and Normalize are applied
    on the GPU by :func:`_normalize`.
    """

    def __init__(self, pipeline: transforms.Compose, views: int) -> None:
        steps = pipeline.transforms
        cut = next(i for i, t in enumerate(steps) if isinstance(t, transforms.ToTensor))
        rest = steps[cut + 1:]
        if len(rest) != 1 or not isinstance(rest[0], transforms.Normalize):
            raise ValueError("Expected the pipeline to end with ToTensor, Normalize.")
        self.pre, self.views = steps[:cut], views
        self.mean, self.std = rest[0].mean, rest[0].std

    def __call__(self, img):
        out = []
        for _ in range(self.views):
            x = img
            for step in self.pre:
                x = step(x)
            out.append(torch.from_numpy(np.array(x)).permute(2, 0, 1))
        return torch.stack(out)


def _normalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    """uint8 ``(N,3,H,W)`` → normalized float. All-zero images are the loader's
    padding for missing players, which stays zero *after* normalization there."""
    padding = (x == 0).flatten(1).all(dim=1)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    out = (x.float() / 255 - m) / s
    out[padding] = 0
    return out


def _load_datasets(cache_dir: Path, cfg) -> dict:
    """The three crop datasets; pickled because parsing the annotations from
    the external drive takes minutes and their records are small."""
    from src.data.kaggle_data_loader import VolleyballDataset

    path = cache_dir / "datasets.pkl"
    if path.is_file():
        return pickle.loads(path.read_bytes())
    datasets = {
        s: VolleyballDataset(mode=s, full_image=False, crop=True, n_frames=cfg.n_frames, with_teams=True)
        for s in SPLITS
    }
    for ds in datasets.values():
        ds._frame_index = {}  # only needed while building the records
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(datasets))
    tmp.rename(path)
    return datasets


def _stage_frames(clips: list[tuple[str, str, tuple[str, ...]]], out: Path) -> str:
    """Copy each ``(video, clip, frame names)`` from the LMDB to ``out/video/clip/``."""
    import lmdb

    start, copied = time.time(), 0
    env = lmdb.open(str(FRAMES_LMDB_DIR), readonly=True, lock=False, readahead=True)
    for video, clip, names in sorted(clips):  # LMDB keys are sorted strings
        target = out / video / clip
        if target.is_dir():
            continue
        tmp = out / video / f"{clip}.tmp"
        shutil.rmtree(tmp, ignore_errors=True)  # leftover of an interrupted copy
        tmp.mkdir(parents=True)
        with env.begin(buffers=True) as txn:
            for name in sorted(set(names)):
                data = txn.get(f"{video}/{clip}/{name}".encode())
                if data is None:
                    raise KeyError(f"{video}/{clip}/{name} is not in the LMDB.")
                (tmp / name).write_bytes(data)
        tmp.rename(target)
        copied += 1
    env.close()
    return f"copied {copied} clips in {time.time() - start:.0f}s"


@torch.no_grad()
def _extract(backbone, crops: torch.Tensor, views: _Views, T: int, device, chunk: int) -> torch.Tensor:
    """uint8 ``(T', P, V, 3, H, W)`` → float16 ``(V, T, P, D)`` on the CPU."""
    if crops.shape[0] < T:  # short clip: collate would zero-pad the time axis
        crops = torch.cat([crops, crops.new_zeros(T - crops.shape[0], *crops.shape[1:])])
    t, p, v = crops.shape[:3]
    flat = crops.permute(2, 0, 1, 3, 4, 5).reshape(v * t * p, *crops.shape[3:])
    while True:
        try:
            feats = [
                backbone(
                    _normalize(c.to(device), views.mean, views.std)
                    .contiguous(memory_format=torch.channels_last),
                ).half().cpu()
                for c in flat.split(chunk)
            ]
            return torch.cat(feats).view(v, t, p, -1)
        except torch.OutOfMemoryError:  # other programs share this GPU
            if chunk <= 8:
                raise
            chunk //= 2
            torch.cuda.empty_cache()


def build(cfg, limit: int | None = None, workers: int = 10) -> None:
    from models.baseline10_common import build_person
    from utils.utility import get_device, load_model

    cache_dir = Path(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(cfg.device)
    person = build_person(cfg.stage_a_checkpoint, cfg)
    load_model(cfg.stage_a_checkpoint, person)
    backbone = person.extractor.to(device, memory_format=torch.channels_last)

    t0 = time.time()
    datasets = _load_datasets(cache_dir, cfg)
    print(f"datasets ready in {time.time() - t0:.0f}s", flush=True)
    pipelines = build_transforms(cfg)

    # One spawned process copies the splits in order while this one extracts.
    stager, staged = ProcessPoolExecutor(1, mp_context=get_context("spawn")), {}
    if FRAMES_LMDB_DIR.is_dir():
        for split in SPLITS:
            clips = [(rec[0], rec[1], rec[3]) for rec in datasets[split]._records[:limit]]
            staged[split] = stager.submit(_stage_frames, clips, cache_dir / "frames")
    stager.shutdown(wait=False)

    for split in SPLITS:
        ds = datasets[split]
        if split in staged:
            print(f"{split}: {staged[split].result()}", flush=True)
            ds.dataset_dir = cache_dir / "frames"
        views = _Views(pipelines[split], cfg.train_views if split == "train" else 1)
        ds.transform = views
        out_dir = cache_dir / split
        out_dir.mkdir(exist_ok=True)
        if (out_dir / "done.json").is_file() and not limit:
            print(f"{split}: already cached", flush=True)
            continue

        by_video: dict[str, list[int]] = {}
        for i, sample in enumerate(ds.samples):
            by_video.setdefault(sample[0], []).append(i)
        todo = [v for v in by_video if limit or not (out_dir / f"{v}.pt").is_file()]
        order = [i for v in todo for i in by_video[v]][:limit]

        torch.manual_seed(cfg.seed)
        loader = DataLoader(
            Subset(ds, order), batch_size=None, num_workers=workers, prefetch_factor=2,
        )
        start, shard = time.time(), []
        for n, (index, (crops, _labels, label, teams)) in enumerate(zip(order, loader), 1):
            if crops.numel() == 0:
                raise RuntimeError(f"No player crops for {ds.samples[index][:2]}.")
            # Half precision (~0.4% feature error, 1.6x faster) only for the
            # jittered train views; validation and test stay exact.
            with torch.autocast(device.type, torch.float16, enabled=split == "train" and device.type == "cuda"):
                feats = _extract(backbone, crops, views, cfg.n_frames, device, chunk=64)
            video, clip = ds.samples[index][:2]
            shard.append({
                "clip": f"{video}/{clip}", "features": feats, "label": int(label),
                "teams": teams[: feats.shape[2]].clone(),
            })
            if not limit and len(shard) == len(by_video[video]):
                tmp = out_dir / f"{video}.tmp"
                torch.save(shard, tmp)
                tmp.rename(out_dir / f"{video}.pt")
                shard = []
                rate = n / (time.time() - start)
                print(f"{split}: video {video} saved, {n}/{len(order)} clips, "
                      f"{rate:.2f} clips/s, {(len(order) - n) / rate / 60:.0f} min left", flush=True)
        if limit:
            print(f"{split}: {n / (time.time() - start):.2f} clips/s over {n} clips, "
                  f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        else:
            (out_dir / "done.json").write_text(json.dumps({
                "clips": len(ds.samples), "views": views.views, "backbone": cfg.stage_a_checkpoint,
            }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--limit", type=int, default=None, help="Clips per split; writes no features.")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    with initialize_config_dir(version_base=None, config_dir=str(BASE_DIR / "configs")):
        config = compose(config_name="baseline10")
    build(config, limit=args.limit, workers=args.workers)
