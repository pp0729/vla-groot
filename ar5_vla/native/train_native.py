"""Start an ordinary N1.5 fine-tune from this dataset with the native AR5 configuration."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime


def repository(explicit):
    root = Path.home() / "projects"
    candidates = [explicit] if explicit else [
        root / "vla-robotics-pipeline/managed-repos/groot",
        root / "Isaac-GR00T-n1d5",
        Path("__AR5_COMPUTE_ROOT__/gr00t-n15/Isaac-GR00T-n1d5"),
        Path.cwd(),
    ]
    for path in candidates:
        path = Path(path).expanduser().resolve()
        if all((path / f).is_file() for f in ["scripts/gr00t_finetune.py", "gr00t/model/gr00t_n1.py"]):
            return path
    raise ValueError("请用 --repo 指定已有的 Isaac-GR00T N1.5 目录。")


def run(data, repo, checkpoint, steps, batch_size, output=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 看不到 CUDA GPU。数据已保存，可在训练机运行 train_native.py。")
    from huggingface_hub import snapshot_download
    if checkpoint is None:
        checkpoint = snapshot_download("nvidia/GR00T-N1.5-3B", local_files_only=True)
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not (checkpoint / "config.json").is_file():
        raise ValueError("请用 --model 指定已有的 GR00T-N1.5-3B 权重目录。")
    if min(steps, batch_size) < 1:
        raise ValueError("步数和 batch size 必须大于零。")
    if output is None:
        output = data.parent / "AR5_native_checkpoints" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"训练输出路径已存在：{output}")
    code = data / "training"
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join([str(code), str(repo)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    cmd = [sys.executable, "-B", str(repo / "scripts/gr00t_finetune.py"),
           "--dataset-path", str(data), "--data-config", "ar5_native_config:AR5LeftNativeConfig",
           "--embodiment-tag", "new_embodiment", "--base-model-path", str(checkpoint),
           "--num-gpus", "1", "--batch-size", str(batch_size), "--max-steps", str(steps),
           "--save-steps", str(steps), "--video-backend", "decord", "--dataloader-num-workers", "2",
           "--report-to", "tensorboard", "--output-dir", str(output)]
    print(f"开始官方微调：{steps} 步，batch size {batch_size}。输出：{output}", flush=True)
    subprocess.run(cmd, cwd=repo, env=env, check=True)
    print(f"训练运行完成。输出：{output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = Path(__file__).resolve().parent
    run(data, repository(args.repo), args.model, args.steps, args.batch_size, args.output)


if __name__ == "__main__":
    main()
