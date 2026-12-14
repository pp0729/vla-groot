"""Loopback RGB-only prediction service for the evaluated left AR5 policy on __AR5_COMPUTE_NAME__."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import select
import struct
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, UnidentifiedImageError


REPO = Path("__AR5_COMPUTE_ROOT__/gr00t-n15/Isaac-GR00T-n1d5")
DATA = Path("__AR5_COMPUTE_ROOT__/gr00t-datasets/AR5_left_native_pickplace_20261203")
CHECKPOINT = Path("__AR5_COMPUTE_ROOT__/gr00t-experiments/AR5_left_native_20261204_095557/checkpoint-10000")
TASK = "pick up the cyan object from the purple tray and place it in the red tube"
CAMERA_KEYS = ("video.cam_high", "video.cam_left_wrist", "video.cam_right_wrist")
LANGUAGE_KEY = "annotation.human.action.task_description"
ACTION_KEYS = ("action.left_flange_delta_xyz", "action.left_flange_delta_rotvec", "action.left_gripper")
PROTOCOL = "AR5RGB01"
HEADER = struct.Struct("!8sIII")
MAX_JPEG = 4 * 1024 * 1024
MAX_PIXELS = 8_500_000
HORIZON = 16


def decode_body(raw):
    if len(raw) < HEADER.size:
        raise ValueError("Incomplete AR5RGB01 header")
    tag, *sizes = HEADER.unpack_from(raw)
    if tag != PROTOCOL.encode("ascii") or any(s < 1 or s > MAX_JPEG for s in sizes):
        raise ValueError("Invalid AR5RGB01 header or image size")
    if len(raw) != HEADER.size + sum(sizes):
        raise ValueError("Request length differs from RGB image lengths")
    offset = HEADER.size
    frames = []
    for size in sizes:
        encoded = raw[offset:offset + size]
        offset += size
        try:
            with Image.open(io.BytesIO(encoded)) as pic:
                if pic.format != "JPEG" or pic.mode != "RGB":
                    raise ValueError("Each camera view must be a colour JPEG")
                if pic.width * pic.height > MAX_PIXELS:
                    raise ValueError("Camera image exceeds limit")
                frames.append(np.array(pic, dtype=np.uint8, copy=True))
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Could not decode camera JPEG") from exc
    return frames


def build_observation(images):
    if len(images) != len(CAMERA_KEYS):
        raise ValueError("Expected fixed, left wrist and right wrist RGB frames")
    observation = {}
    for key, image in zip(CAMERA_KEYS, images):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected uint8 HxWx3 at {key}")
        observation[key] = image[None, None, ...]
    observation[LANGUAGE_KEY] = np.array([TASK], dtype=object)
    return observation


def action_values(reply):
    chunks = []
    for key, width in zip(ACTION_KEYS, (3, 3, 1)):
        value = np.asarray(reply[key], dtype=np.float64)
        if value.shape != (1, HORIZON, width) or not np.isfinite(value).all():
            raise ValueError(f"Missing or invalid native physical action values for {key}")
        chunks.append(value[0])
    return np.concatenate(chunks, axis=1)


def load_predictor():
    os.environ["HF_HOME"] = "__AR5_COMPUTE_ROOT__/cache/huggingface"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    sys.path[:0] = [str(DATA / "training"), str(REPO)]
    import torch
    from ar5_native_config import AR5LeftNativeConfig
    from gr00t.model.policy import Gr00tPolicy

    state = json.loads((CHECKPOINT / "trainer_state.json").read_text())
    meta = json.loads((CHECKPOINT / "experiment_cfg/metadata.json").read_text())
    tasks = [json.loads(row) for row in (DATA / "meta/tasks.jsonl").read_text().splitlines() if row.strip()]
    if state.get("global_step") != 10000 or "new_embodiment" not in meta:
        raise RuntimeError("Checkpoint and embodiment metadata do not match the evaluated AR5 policy")
    if len(tasks) != 1 or tasks[0].get("task") != TASK:
        raise RuntimeError("Dataset task text differs from the evaluated AR5 policy")
    cfg = AR5LeftNativeConfig()
    modalities = cfg.modality_config()
    if (tuple(cfg.video_keys) != (CAMERA_KEYS[1], CAMERA_KEYS[2], CAMERA_KEYS[0])
            or list(cfg.language_keys) != [LANGUAGE_KEY] or tuple(cfg.action_keys) != ACTION_KEYS
            or list(cfg.observation_indices) != [0] or list(cfg.action_indices) != list(range(HORIZON))
            or "state" in modalities):
        raise RuntimeError("Dataset field mapping differs from the evaluated AR5 policy")
    if not torch.cuda.is_available():
        raise RuntimeError("Selected __AR5_COMPUTE_NAME__ GPU is unavailable")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    policy = Gr00tPolicy(model_path=str(CHECKPOINT), embodiment_tag="new_embodiment",
                         modality_config=modalities, modality_transform=cfg.transform(),
                         denoising_steps=4, device="cuda")
    def predict(images):
        with torch.inference_mode():
            return action_values(policy.get_action(build_observation(images)))
    return predict


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(12)

    def send_json(self, status, value):
        payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path != "/health":
            self.send_json(404, {"error": "Unknown route"})
            return
        self.send_json(200, {
            "ready": True, "protocol": PROTOCOL, "checkpoint": str(CHECKPOINT), "task": TASK,
            "camera_order": list(CAMERA_KEYS), "action_keys": list(ACTION_KEYS),
            "action_units": ["m", "m", "m", "rad", "rad", "rad", "target_open_fraction"],
            "horizon": HORIZON, "denoising_steps": 4,
        })

    def do_POST(self):
        if self.path != "/predict":
            self.send_json(404, {"error": "Unknown route"})
            return
        if self.headers.get_content_type() != "application/octet-stream":
            self.send_json(415, {"error": "Expected application/octet-stream"})
            return
        if not self.server.predict_lock.acquire(blocking=False):
            self.send_json(409, {"error": "Another observation is being processed"})
            return
        try:
            try:
                size = int(self.headers.get("Content-Length", ""))
                if size < HEADER.size or size > HEADER.size + 3 * MAX_JPEG:
                    raise ValueError("Invalid Content-Length")
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Incomplete body")
                images = decode_body(body)
            except (ValueError, TimeoutError) as exc:
                self.send_json(400, {"error": str(exc)})
                return
            try:
                start = time.monotonic()
                result = np.asarray(self.server.predictor(images), dtype=np.float64)
                elapsed = (time.monotonic() - start) * 1000
                if result.shape != (HORIZON, 7) or not np.isfinite(result).all():
                    raise ValueError("Expected a finite 16 x 7 action matrix")
            except Exception as exc:
                traceback.print_exc()
                self.send_json(500, {"error": str(exc)})
                return
            self.send_json(200, {"protocol": PROTOCOL, "actions": result.tolist(),
                                 "inference_ms": round(elapsed, 2),
                                 "input_sha256": hashlib.sha256(body).hexdigest()})
        finally:
            self.server.predict_lock.release()

    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code, size)


def make_server(port, predictor):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.predictor = predictor
    server.predict_lock = threading.Lock()
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=51685)
    parser.add_argument("--gpu", type=int, help="Physical __AR5_COMPUTE_NAME__ GPU index when explicitly selected")
    parser.add_argument("--owner-stdin", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.owner_stdin:
        def watch_owner():
            # This server owns no actuators. Release its GPU if the workstation leaves.
            try:
                while select.select([sys.stdin], [], [], 20)[0]:
                    if sys.stdin.buffer.readline() != b"PING\n":
                        break
            finally:
                os._exit(0)
        threading.Thread(target=watch_owner, daemon=True).start()
    if not 1 <= args.port <= 65535 or (args.gpu is not None and args.gpu < 0):
        parser.error("Invalid port or GPU index")
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.chdir(REPO)
    with make_server(args.port, None) as server:
        print(f"Loading {CHECKPOINT}", flush=True)
        server.predictor = load_predictor()
        print(f"AR5_POLICY_READY http://127.0.0.1:{args.port}/health", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
