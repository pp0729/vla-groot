"""Download the results of an offline replay of the trained AR5 checkpoint."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from zipfile import ZipFile

NODE = "__AR5_COMPUTE_HOST__"
TRAIN_ROOT = "__AR5_COMPUTE_ROOT__/gr00t-experiments"
REPO = "__AR5_COMPUTE_ROOT__/gr00t-n15/Isaac-GR00T-n1d5"
DATA = "__AR5_COMPUTE_ROOT__/gr00t-datasets/AR5_left_native_pickplace_20261203"
PYTHON = "__AR5_COMPUTE_ROOT__/miniconda3/envs/gr00t-n15/bin/python"

BOOT = r"""
import json, re, sys, tempfile
from pathlib import Path
experiment_root, dataset, device = sys.argv[1:]
root = Path(experiment_root)
eligible = sorted(p for p in root.glob("AR5_left_native_*/checkpoint-10000")
                  if p.is_dir() and re.fullmatch(r"AR5_left_native_\d{8}_\d{6}", p.parent.name))
if not eligible:
    sys.exit("未找到这批训练的 checkpoint-10000。请核对训练终端打印的 output_dir。")
checkpoint = eligible[-1]
state = json.loads((checkpoint / "trainer_state.json").read_text())
if state["global_step"] != 10000:
    sys.exit(f"回执步数为 {state['global_step']}。请核对训练输出 {checkpoint}")
if not (checkpoint / "experiment_cfg/metadata.json").is_file():
    sys.exit(f"缺少推理用的动作统计信息 {checkpoint}/experiment_cfg/metadata.json")
if not (Path(dataset) / "training/ar5_native_config.py").is_file():
    sys.exit(f"数据集内没有左臂训练配置 {dataset}/training/ar5_native_config.py")
print("评估权重", checkpoint, flush=True)
print("数据集", dataset, flush=True)
import torch
if not torch.cuda.is_available():
    sys.exit(f"训练环境无法使用所选 GPU {device}")
print("GPU", device, torch.cuda.get_device_name(0), flush=True)
out = Path(tempfile.mkdtemp(prefix="offline_eval_", dir=checkpoint.parent))
print("AR5_RESULT_DIR=" + str(out), flush=True)
sys.argv = ["evaluate.py", "--checkpoint", str(checkpoint), "--dataset", dataset, "--output", str(out)]
"""

def main():
    parser = argparse.ArgumentParser(description="在 __AR5_COMPUTE_NAME__ 上用第 10000 步的权重复核 28 条左臂抓放。")
    parser.add_argument("--gpu", type=int, default=0, help="__AR5_COMPUTE_NAME__ 物理 GPU 编号，默认沿用训练卡 0")
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu 必须大于或等于 0")
    package = Path(sys.argv[0]).resolve()
    with ZipFile(package) as bundle:
        driver = bundle.read("evaluate.py").decode("utf-8")
    bootstrap = BOOT + "\nexec(compile(" + repr(driver) + ", 'evaluate.py', 'exec'))\n"
    env = ["HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_HOME=__AR5_COMPUTE_ROOT__/cache/huggingface",
           "MPLBACKEND=Agg", "NO_ALBUMENTATIONS_UPDATE=1", f"CUDA_VISIBLE_DEVICES={args.gpu}",
           f"PYTHONPATH={DATA}/training:{REPO}"]
    run_command = "cd " + shlex.quote(REPO) + " && exec " + shlex.join(
        ["env", *env, PYTHON, "-B", "-u", "-", TRAIN_ROOT, DATA, str(args.gpu)])
    with tempfile.TemporaryDirectory(prefix="ar5-eval-ssh-") as temp:
        connection = ["-o", "ControlMaster=auto", "-o", "ControlPersist=30", "-o", f"ControlPath={temp}/sock"]
        # An input file keeps SSH password prompts on the terminal, and permits live logs.
        source = Path(temp)/"run.py"
        source.write_text(bootstrap, encoding="utf-8")
        remote_output = None
        with source.open("rb") as stream, subprocess.Popen(
            ["ssh", *connection, NODE, run_command], stdin=stream, stdout=subprocess.PIPE,
            text=True, errors="replace", bufsize=1
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                if line.startswith("AR5_RESULT_DIR="):
                    remote_output = Path(line.partition("=")[2].strip())
            if process.wait() != 0:
                sys.exit("离线评估未完成，请保留上方最后的错误信息。")
        if not remote_output or remote_output.parent.parent != Path(TRAIN_ROOT):
            sys.exit("服务器没有返回本次评估的结果目录。")
        folder = package.parent / f"AR5_左臂评估_{remote_output.parent.name[16:]}_{remote_output.name}"
        folder.mkdir()
        names = ("summary.json", "episodes.csv", "episode_000000.png")
        command = ["scp", *connection, *(f"{NODE}:{remote_output}/{name}" for name in names), str(folder)]
        subprocess.run(command, check=True)
        if not all((folder / n).is_file() for n in names):
            sys.exit(f"结果未完整复制，服务器目录 {remote_output}，本机目录 {folder}")
        print(f"本机结果目录：{folder}\n第 1 条抓放对照图：{folder/'episode_000000.png'}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
