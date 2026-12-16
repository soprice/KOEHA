"""Built-in local llama.cpp translation server (CUDA primary, Vulkan fallback).

Starts on an ephemeral loopback port with thinking disabled, no multimodal projector,
tuned KV cache for real-time subtitle translation, and terminates cleanly on Stop to
release all GPU VRAM immediately.
"""
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx

from koeha.core.runtime_tools import external_popen
from koeha.models.catalog import (
    is_ready,
    translation_model_path,
    translation_server_executable,
)

LOCAL_CTX_SIZE = 4096
LOCAL_PARALLEL_SLOTS = 2
LOCAL_BATCH_SIZE = 512
QWEN35_DEFAULT_TEMP = "0.3"
QWEN35_DEFAULT_TOP_P = "0.8"
QWEN35_DEFAULT_TOP_K = "20"
QWEN35_DEFAULT_MIN_P = "0"
QWEN35_DEFAULT_REPEAT_PENALTY = "1.0"
QWEN35_DEFAULT_PRESENCE_PENALTY = "0.2"


def is_qwen35_model(model_id: str) -> bool:
    normalized = (model_id or "").casefold()
    return "qwen3.5" in normalized or "qwen35" in normalized


class LocalTranslationServer:
    def __init__(self, root: Path, model, cancel=lambda: False, status=lambda _: None):
        self.root = Path(root)
        self.model = model
        self.cancel = cancel
        self.process = None
        self.log = None
        self.client = None
        self.url = ""
        self.backend = ""
        try:
            if not is_ready(self.root, model):
                raise RuntimeError("Download the selected built-in translation model in Models before starting.")
            resolved = translation_server_executable(self.root)
            gguf = translation_model_path(self.root, model.id)
            if resolved is None or gguf is None:
                raise RuntimeError("Download the selected built-in translation model in Models before starting.")
            executable, self.backend = resolved
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            self.url = f"http://127.0.0.1:{port}/v1"
            self.log = (self.root / "translation.log").open("w", encoding="utf-8")
            self.client = httpx.Client(timeout=30, trust_env=False)
            status("Loading local translation model")
            command = self.build_command(executable, gguf, port, backend=self.backend, model_id=model.id)
            server_env = os.environ.copy()
            server_env.setdefault("CUDA_CACHE_MAXSIZE", "2147483648")
            self.process = external_popen(
                command,
                stdout=self.log,
                stderr=self.log,
                env=server_env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._wait_ready(f"http://127.0.0.1:{port}/health")
        except BaseException:
            self.close()
            raise

    @staticmethod
    def build_command(
        executable: Path,
        gguf: Path,
        port: int,
        *,
        backend: str,
        model_id: str = "",
    ) -> list[str]:
        # CUDA handles Q8_0 KV cache at full speed (~3.3 GiB VRAM); Vulkan b12110 needs F16 KV
        # to avoid multi-second prompt stalls on Gemma 4's hybrid sliding-window attention.
        kv_type = "q8_0" if backend == "cuda" else "f16"
        threads = str(min(10, max(4, (os.cpu_count() or 4) // 2)))
        qwen35 = is_qwen35_model(model_id)
        command = [
            str(executable),
            "-m", str(gguf),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-c", str(LOCAL_CTX_SIZE),
            "--parallel", str(LOCAL_PARALLEL_SLOTS),
            # Qwen 3.5 hybrid Gated DeltaNet slots stay faster and keep clean recurrent checkpoints
            # per slot with --no-kv-unified when running parallel final + draft subtitle slots.
            "--no-kv-unified" if qwen35 else "--kv-unified",
            "--cache-type-k", kv_type,
            "--cache-type-v", kv_type,
            "-b", str(LOCAL_BATCH_SIZE),
            "-ub", str(LOCAL_BATCH_SIZE),
            "-fa", "on",
            "-t", threads,
            "--reasoning", "off",
            "--reasoning-budget", "0",
            "--jinja",
            "--no-webui",
        ]
        if qwen35:
            command.extend([
                "--temp", QWEN35_DEFAULT_TEMP,
                "--top-p", QWEN35_DEFAULT_TOP_P,
                "--top-k", QWEN35_DEFAULT_TOP_K,
                "--min-p", QWEN35_DEFAULT_MIN_P,
                "--repeat-penalty", QWEN35_DEFAULT_REPEAT_PENALTY,
                "--presence-penalty", QWEN35_DEFAULT_PRESENCE_PENALTY,
            ])
        return command

    def _wait_ready(self, health_url: str, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.cancel():
                raise InterruptedError("Local translation loading cancelled")
            if self.process.poll() is not None:
                raise RuntimeError(f"Local translation server exited. See {self.log.name}")
            try:
                if self.client.get(health_url).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        raise TimeoutError("Local translation model did not load within 120 seconds")

    def warmup(self, system_prompt: str) -> None:
        """Prefill the active system prompt into the KV cache before live audio arrives."""
        if not system_prompt or self.cancel() or self.client is None:
            return
        try:
            self.client.post(
                self.url + "/chat/completions",
                json={
                    "model": self.model.id,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": "ok"},
                    ],
                    "max_tokens": 1,
                    "temperature": 0,
                    "cache_prompt": True,
                },
                timeout=30,
            )
        except httpx.HTTPError:
            pass

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.client is not None:
            self.client.close()
            self.client = None
        if self.log is not None:
            self.log.close()
            self.log = None
