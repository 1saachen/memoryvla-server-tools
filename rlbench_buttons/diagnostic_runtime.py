"""Run the existing RLBench policy worker from a separate MemoryVLA environment."""

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys

from eval_buttons import MAX_CHUNK_STEPS, read_policy


def add_policy_arguments(parser, *, checkpoint_required=True):
    parser.add_argument("--checkpoint", type=Path, required=checkpoint_required,
                        help="MemoryVLA .pt in the original run's checkpoints directory")
    parser.add_argument("--model-repo", type=Path, default=os.environ.get("MEMVLA_REPO"),
                        help="MemoryVLA checkout (default: MEMVLA_REPO or current directory)")
    parser.add_argument("--model-python", type=Path,
                        default=os.environ.get("MEMVLA_PYTHON", sys.executable),
                        help="Interpreter with MemoryVLA installed (default: MEMVLA_PYTHON or current Python)")
    parser.add_argument("--model-gpu", help="CUDA device UUID or visible device list for the worker")
    parser.add_argument("--mem-length", type=int, help="Override memory capacity (default: checkpoint setting)")


@contextmanager
def open_policy(args, *, chunk_steps=1):
    checkpoint = args.checkpoint.resolve()
    repo = (args.model_repo or Path.cwd()).resolve()
    interpreter = args.model_python.absolute()  # Preserve venv symlinks on Linux.
    for path in (checkpoint, repo / "train.py", interpreter):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not 1 <= chunk_steps <= MAX_CHUNK_STEPS:
        raise ValueError(f"chunk_steps must be in 1..{MAX_CHUNK_STEPS}")
    if args.mem_length is not None and args.mem_length < 1:
        raise ValueError("--mem-length must be positive")

    # VirtualGL belongs to the simulator. The policy worker runs in its own environment.
    env = {key: value for key, value in os.environ.items()
           if key != "LD_PRELOAD" and not key.startswith("VGL_")}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(repo), env.get("PYTHONPATH"))))
    env["TOKENIZERS_PARALLELISM"] = "false"
    if args.model_gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.model_gpu
    worker = Path(__file__).resolve().with_name("eval_buttons.py")
    command = [str(interpreter), "-u", str(worker), "--policy-worker", str(checkpoint),
               str(chunk_steps), str(args.mem_length or 0)]
    with subprocess.Popen(command, cwd=repo, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", bufsize=1) as policy:
        try:
            info = read_policy(policy)
            if info.get("ready") is not True or "mem_length" not in info:
                raise RuntimeError(f"Unexpected policy startup response: {info}")
            if args.mem_length is not None and info["mem_length"] != args.mem_length:
                raise RuntimeError(f"Worker loaded memory capacity {info['mem_length']}, expected {args.mem_length}")
            yield policy, info
        finally:
            policy.stdin.close()
            if policy.poll() is None:
                policy.terminate()
                try:
                    policy.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    policy.kill()
