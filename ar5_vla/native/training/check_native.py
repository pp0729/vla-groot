"""Open real dense AR5 rows with the unchanged N1.5 loader and official collator."""
import argparse
import json
from pathlib import Path
import sys


def check(dataset_dir):
    import numpy as np
    import decord
    import torch
    import pyarrow.parquet as pq
    from ar5_native_config import AR5LeftNativeConfig
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.transforms import DefaultDataCollator

    meta = dataset_dir / "meta"
    modalities = json.loads((meta / "modality.json").read_text())
    if modalities.get("state"):
        raise ValueError("This release uses three images and task text as observations.")
    cfg = AR5LeftNativeConfig()
    if set(modalities["action"]) != {k.split(".")[1] for k in cfg.action_keys}:
        raise ValueError("Expected delta xyz, delta rotvec and scalar gripper actions.")
    for key, start, end, absolute in (("left_flange_delta_xyz", 0, 3, False),
                                      ("left_flange_delta_rotvec", 3, 6, False), ("left_gripper", 6, 7, True)):
        spec = modalities["action"][key]
        if (spec["start"], spec["end"], spec["absolute"]) != (start, end, absolute):
            raise ValueError(f"Unexpected action layout or boundary padding for {key}")
    ds = LeRobotSingleDataset(dataset_path=dataset_dir, modality_configs=cfg.modality_config(),
                              transforms=cfg.transform(), embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                              video_backend="decord")
    if not len(ds):
        raise ValueError("Empty dataset")
    samples = {}
    indexed_steps = {tuple(map(int, step)): i for i, step in enumerate(ds.all_steps)}
    total_frames = 0
    event_counts = {"closing": 0, "opening": 0}
    for episode, length in zip(ds.trajectory_ids, ds.trajectory_lengths):
        episode, length = int(episode), int(length)
        chunk = ds.get_episode_chunk(episode)
        filename = ds.data_path_pattern.format(episode_index=episode, episode_chunk=chunk)
        table = pq.read_table(dataset_dir / filename, columns=["timestamp", "action"])
        values = np.asarray(table["action"].to_pylist())
        if values.shape != (length, 7) or not np.isfinite(values).all():
            raise ValueError(f"{filename}: missing or invalid dense arm/gripper command")
        jaw = values[:, -1]
        if (jaw < 0).any() or (jaw > 1).any():
            raise ValueError(f"{filename}: opening outside [0,1]")
        if length < len(cfg.action_indices):
            raise ValueError(f"{filename}: no complete 16-step sample")
        samples[f"episode_{episode}"] = (episode, 0)
        for kind, edges in (("closing", np.flatnonzero(np.diff(jaw) < 0) + 1),
                            ("opening", np.flatnonzero(np.diff(jaw) > 0) + 1)):
            event_counts[kind] += len(edges)
            if len(edges):
                samples.setdefault(kind, (episode, min(max(int(edges[0]) - 1, 0), length-16)))
        requested = np.asarray(table["timestamp"].to_numpy())
        for key in cfg.video_keys:
            path = ds.get_video_path(episode, key.split(".", 1)[1])
            reader = decord.VideoReader(str(path), num_threads=1)
            if len(reader) != length:
                raise ValueError(f"{path}: decoded video and action row counts differ")
            stamps = np.asarray(reader.get_frame_timestamp(np.arange(length)))[:, 0]
            # Match N1.5's decord nearest-start lookup, including exact tie-breaking.
            if np.any(np.diff(stamps) <= 0):
                raise ValueError(f"{path}: unordered presentation timestamps")
            hi = np.searchsorted(stamps, requested).clip(0, length-1)
            lo = (hi-1).clip(0, length-1)
            nearest = np.where(abs(requested-stamps[lo]) <= abs(requested-stamps[hi]), lo, hi)
            if not np.array_equal(nearest, np.arange(length)):
                raise ValueError(f"{path}: official video lookup would return a different source row")
        total_frames += length
    batcher = DefaultDataCollator()
    for name, step in samples.items():
        out = ds[indexed_steps[step]]
        batch = batcher([out])
        expected_mask = np.zeros((16, 32), dtype=bool)
        expected_mask[:, :7] = True
        if not np.array_equal(batch["action_mask"][0].cpu().numpy(), expected_mask):
            raise ValueError(f"{name}: dense physical action dimensions changed in official transform")
        if not np.isfinite(batch["action"].cpu().numpy()).all():
            raise ValueError(f"{name}: non-finite native normalized actions")
        actual = np.stack(ds.curr_traj_data["action"].iloc[step[1]:step[1]+16])
        # Using native inverse transforms verifies the action order and scaling for the
        # training/inference pair, not just an expected mask or shape.
        unpacked = ds.transforms.unapply({"action": torch.as_tensor(out["action"])})
        restored = np.concatenate([np.asarray(unpacked[key]) for key in cfg.action_keys], axis=-1)
        if not np.allclose(restored, actual, atol=2e-6, rtol=1e-5):
            raise ValueError(f"{name}: native decoder did not reconstruct physical command values")
        if (batch["state_mask"].any().item()
                or batch["eagle_pixel_values"].shape[0] != 3 or "eagle_input_ids" not in batch):
            raise ValueError(f"{name}: unexpected camera/language/state batch")
    return {"episodes": len(ds.trajectory_ids), "frames": total_frames, "native_config": type(cfg).__name__,
            "source_aligned_video_frames": len(cfg.video_keys) * total_frames,
            "action_shape_before_standard_padding": [16, 7], "gripper_changes": event_counts,
            "native_samples": {name: list(v) for name, v in samples.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    result = json.dumps(check(args.dataset.resolve()), indent=2, ensure_ascii=False)
    if args.report:
        args.report.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
