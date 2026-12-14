"""Offline AR5 N1.5 replay. Inputs are recorded images and task text only."""
import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np


ACTION_KEYS = (
    "action.left_flange_delta_xyz",
    "action.left_flange_delta_rotvec",
    "action.left_gripper",
)
ACTION_WIDTHS = (3, 3, 1)
HORIZON = 16


def observation(step, video_keys, language_key):
    batch = {}
    for key in video_keys:
        video = np.asarray(step[key])
        if video.ndim != 4 or video.shape[0] != 1 or video.shape[-1] != 3:
            raise ValueError(f"{key}: expected (1, H, W, 3), got {video.shape}")
        batch[key] = np.expand_dims(video, axis=0)
    text = np.asarray(step[language_key], dtype=object)
    if text.size != 1 or not isinstance(text.item(), str) or not text.item().strip():
        raise ValueError(f"{language_key}: expected a single task string, got {text!r}")
    # GR00TTransform selects batch item i and passes its scalar text to Eagle.
    batch[language_key] = np.expand_dims(np.asarray(text.item(), dtype=object), axis=0)
    return batch


def action_matrix(data, batched):
    parts = []
    for key, width in zip(ACTION_KEYS, ACTION_WIDTHS):
        values = np.asarray(data[key], dtype=np.float64)
        expected = (1, HORIZON, width) if batched else (HORIZON, width)
        if values.shape != expected or not np.isfinite(values).all():
            raise ValueError(f"{key}: expected finite {expected}, got {values.shape}")
        parts.append(values[0] if batched else values)
    return np.concatenate(parts, axis=-1)


def metrics(target, pred):
    error = np.abs(pred - target)
    jaw_target = target[:, -1] >= 0.5
    jaw_pred = pred[:, -1] >= 0.5
    agree = jaw_target == jaw_pred
    return {
        "rows": len(target),
        "translation_component_mae_mm": float(error[:, :3].mean() * 1000),
        "rotation_vector_component_mae_deg": float(np.rad2deg(error[:, 3:6]).mean()),
        "gripper_target_mae": float(error[:, 6].mean()),
        "gripper_agreement_fraction": float(agree.mean()),
        "gripper_closed_agreement_fraction": float(agree[~jaw_target].mean()) if (~jaw_target).any() else None,
        "gripper_open_agreement_fraction": float(agree[jaw_target].mean()) if jaw_target.any() else None,
    }


def transitions(jaw):
    delta = np.diff((jaw >= 0.5).astype(np.int8))
    return ((np.flatnonzero(delta == -1) + 1).tolist(),
            (np.flatnonzero(delta == 1) + 1).tolist())


def plot_first(path, target, pred, ep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(7, 1, figsize=(11, 12), sharex=True)
    labels = ["dX (mm)", "dY (mm)", "dZ (mm)", "rotvec X (deg)",
              "rotvec Y (deg)", "rotvec Z (deg)", "gripper (open=1)"]
    scales = [1000] * 3 + [180 / np.pi] * 3 + [1]
    for i, (axis, label, scale) in enumerate(zip(axes, labels, scales)):
        axis.plot(target[:, i] * scale, color="#126765", lw=1.7, label="Demonstration")
        axis.plot(pred[:, i] * scale, color="#b75520", lw=1.2, alpha=0.9, label="Prediction")
        axis.set_ylabel(label)
        axis.grid(alpha=0.2)
    axes[0].legend(ncol=2)
    axes[-1].axhline(0.5, ls=":", lw=0.8, color="#666666")
    axes[-1].set_xlabel("Frame index in the demonstration")
    fig.suptitle(f"Left AR5 | Episode {ep:06d} | Open-loop on training data")
    fig.tight_layout()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("checkpoint", "dataset", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    import torch
    from ar5_native_config import AR5LeftNativeConfig
    from gr00t.data.dataset import LeRobotSingleDataset
    from gr00t.model.policy import Gr00tPolicy

    if not torch.cuda.is_available():
        raise RuntimeError("This replay requires the training machine's CUDA environment.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    cfg = AR5LeftNativeConfig()
    mods = cfg.modality_config()
    if list(cfg.action_keys) != list(ACTION_KEYS) or list(cfg.action_indices) != list(range(HORIZON)):
        raise ValueError("Unexpected AR5 action fields or horizon.")
    if len(cfg.video_keys) != 3 or len(cfg.language_keys) != 1 or "state" in mods:
        raise ValueError("Expected the checked three-view, image-and-text AR5 config.")
    ds = LeRobotSingleDataset(dataset_path=args.dataset, modality_configs=mods,
                              video_backend="decord", transforms=None,
                              embodiment_tag="new_embodiment")
    lengths = list(zip(ds.trajectory_ids, ds.trajectory_lengths))
    if len(lengths) != 28 or sum(int(n) for _, n in lengths) != 10539:
        raise ValueError("Expected this run's 28 demonstrations and 10,539 real rows.")
    policy = Gr00tPolicy(model_path=str(args.checkpoint.resolve()), modality_config=mods,
                         modality_transform=cfg.transform(), embodiment_tag="new_embodiment",
                         denoising_steps=4, device="cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    references, predictions, reports = [], [], []
    for ep, count in lengths:
        ep, count = int(ep), int(count)
        truth, prediction = [], []
        for start in range(0, count, HORIZON):
            step = ds.get_step_data(ep, start)
            obs = observation(step, cfg.video_keys, cfg.language_keys[0])
            with torch.inference_mode():
                guess = policy.get_action(obs)
            valid = min(HORIZON, count - start)
            prediction.append(action_matrix(guess, batched=True)[:valid])
            truth.append(action_matrix(step, batched=False)[:valid])
        real, model = np.concatenate(truth), np.concatenate(prediction)
        references.append(real)
        predictions.append(model)
        result = {"episode_index": ep, **metrics(real, model)}
        actual_close, actual_open = transitions(real[:, 6])
        pred_close, pred_open = transitions(model[:, 6])
        result.update(actual_close_frames=actual_close, actual_open_frames=actual_open,
                      predicted_close_frames=pred_close, predicted_open_frames=pred_open)
        reports.append(result)
        if ep == 0:
            plot_first(args.output / "episode_000000.png", real, model, ep)
        print(f"Episode {ep:02d} | {count} rows | jaw agreement "
              f"{100 * result['gripper_agreement_fraction']:.1f}%", flush=True)
    with (args.output / "episodes.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(reports[0]))
        writer.writeheader()
        writer.writerows(reports)
    summary = {
        "checkpoint": str(args.checkpoint.resolve()), "dataset": str(args.dataset.resolve()),
        "evaluation_data": "training demonstrations", "episodes": len(lengths),
        "action_horizon": HORIZON, "denoising_steps": 4, "seed": 42,
        "protocol": "One prediction every 16 real frames from three RGB views and task text; trim the final chunk to the observed length.",
        "gripper_threshold": 0.5,
        **metrics(np.concatenate(references), np.concatenate(predictions)),
    }
    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
