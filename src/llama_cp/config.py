"""Persistent JSON configuration for llama control panel.

Config lives at ~/.config/llama-control-panel/config.json and holds the llama-server
path, the models directory, an optional Hugging Face token, and per-model
launch presets. Writes are atomic; a corrupt file is preserved, not discarded.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

CONFIG_DIR = Path.home() / ".config" / "llama-control-panel"
CONFIG_PATH = CONFIG_DIR / "config.json"

DEFAULT_PRESET: dict[str, Any] = {
    # model source
    "model_source": "local",
    "hf_repo": "",
    "hf_file": "",
    # context / batching
    "ngl": 99,
    "ctx": 4096,
    "batch": 512,
    "ubatch": 512,
    "threads": max(1, (os.cpu_count() or 2) // 2),
    "threads_batch": 0,
    "parallel": 1,
    "flash_attn": "on",
    "kv_offload": True,
    "context_shift": False,
    # cache
    "cache_k": "f16",
    "cache_v": "f16",
    "load_mode": "auto",
    # sampling
    "temp": 0.80,
    "top_k": 40,
    "top_p": 0.95,
    "min_p": 0.05,
    "repeat_penalty": 1.00,
    "repeat_last_n": 64,
    "presence_penalty": 0.00,
    "frequency_penalty": 0.00,
    "seed": -1,
    "n_predict": -1,
    # reasoning / thinking
    "jinja": True,
    "reasoning": "auto",
    "reasoning_effort": "default",
    "reasoning_budget": -1,
    # server
    "host": "127.0.0.1",
    "port": 8080,
    "api_key": "",
    "timeout": 3600,
    "webui": True,
    "props": False,
    "cont_batching": True,
    "warmup": True,
    # extra
    "extra_flags": "",
}


def _normalize_preset(preset: dict[str, Any]) -> dict[str, Any]:
    """Coerce legacy values (e.g. boolean flash_attn) to the current types."""
    flash = preset.get("flash_attn")
    if isinstance(flash, bool):
        preset["flash_attn"] = "on" if flash else "off"
    return preset

DEFAULT_RUNTIME_ROOT = Path.home() / ".local" / "share" / "llama-control-panel"

DEFAULTS: dict[str, Any] = {
    "llama_server_path": "",
    "models_dir": "",
    "hf_token": "",
    "runtime_root": "",
    "model_presets": {},
    "profiles": [],
}


class Config:
    """Read/write access to the on-disk config, with defaults merged in."""

    def __init__(self, path: Path = CONFIG_PATH) -> None:
        self.path = Path(path)
        self._data: dict[str, Any] = json.loads(json.dumps(DEFAULTS))
        self._load()

    # -- persistence -----------------------------------------------------

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            # Keep the user's bytes for inspection instead of overwriting them.
            backup = self.path.with_suffix(self.path.suffix + f".corrupt-{int(time.time())}")
            try:
                self.path.replace(backup)
                log.error("Config unreadable (%s); moved to %s, using defaults", exc, backup)
            except OSError as move_exc:
                log.error("Config unreadable (%s) and could not be moved (%s)", exc, move_exc)
            return
        if not isinstance(raw, dict):
            log.error("Config root is %s, expected object; using defaults", type(raw).__name__)
            return
        for key, value in raw.items():
            self._data[key] = value

    def save(self) -> None:
        """Write atomically: temp file in the same dir, then os.replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=self.path.parent, prefix=".config-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self._data, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o600)  # may contain an HF token
            os.replace(tmp_name, self.path)
        except OSError as exc:
            log.error("Failed to save config to %s: %s", self.path, exc)
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    # -- generic access --------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        self.save()

    # -- typed accessors -------------------------------------------------

    @property
    def llama_server_path(self) -> str:
        return str(self.get("llama_server_path") or "")

    @llama_server_path.setter
    def llama_server_path(self, value: str) -> None:
        self.set("llama_server_path", value)

    @property
    def models_dir(self) -> str:
        return str(self.get("models_dir") or "")

    @models_dir.setter
    def models_dir(self, value: str) -> None:
        self.set("models_dir", value)

    @property
    def runtime_root(self) -> str:
        """Where llama.cpp installs and source checkouts live."""
        return str(self.get("runtime_root") or DEFAULT_RUNTIME_ROOT)

    @runtime_root.setter
    def runtime_root(self, value: str) -> None:
        self.set("runtime_root", value.strip())

    @property
    def hf_token(self) -> str:
        return str(self.get("hf_token") or "")

    @hf_token.setter
    def hf_token(self, value: str) -> None:
        self.set("hf_token", value.strip())

    # -- per-model presets -----------------------------------------------

    def get_preset(self, model_path: str) -> dict[str, Any]:
        """Preset for one model, with any missing keys filled from defaults."""
        presets = self._data.setdefault("model_presets", {})
        stored = presets.get(model_path)
        preset = dict(DEFAULT_PRESET)
        if isinstance(stored, dict):
            preset.update({k: v for k, v in stored.items() if k in DEFAULT_PRESET})
        return _normalize_preset(preset)

    def set_preset(self, model_path: str, preset: dict[str, Any]) -> None:
        presets = self._data.setdefault("model_presets", {})
        presets[model_path] = {k: preset[k] for k in DEFAULT_PRESET if k in preset}
        self.save()

    def delete_preset(self, model_path: str) -> None:
        presets = self._data.setdefault("model_presets", {})
        if presets.pop(model_path, None) is not None:
            self.save()

    # -- named profiles --------------------------------------------------

    def list_profiles(self) -> list[dict[str, Any]]:
        """Stored profiles, oldest first, skipping malformed entries."""
        profiles = self._data.setdefault("profiles", [])
        if not isinstance(profiles, list):
            return []
        return [p for p in profiles if isinstance(p, dict) and p.get("name")]

    def profile_count(self) -> int:
        return len(self.list_profiles())

    def get_profile(self, name: str) -> dict[str, Any] | None:
        for profile in self.list_profiles():
            if profile.get("name") == name:
                return profile
        return None

    def profile_params(self, profile: dict[str, Any]) -> dict[str, Any]:
        """Profile params merged over the defaults, unknown keys dropped."""
        stored = profile.get("params")
        params = dict(DEFAULT_PRESET)
        if isinstance(stored, dict):
            params.update({k: v for k, v in stored.items() if k in DEFAULT_PRESET})
        return _normalize_preset(params)

    def save_profile(self, name: str, model: str, params: dict[str, Any]) -> None:
        """Create or replace a profile. Replacing keeps its position in the list."""
        name = name.strip()
        if not name:
            raise ValueError("profile name must not be empty")
        profiles = self._data.setdefault("profiles", [])
        if not isinstance(profiles, list):
            profiles = []
            self._data["profiles"] = profiles
        entry = {
            "name": name,
            "model": model,
            "params": {k: params[k] for k in DEFAULT_PRESET if k in params},
        }
        for index, existing in enumerate(profiles):
            if isinstance(existing, dict) and existing.get("name") == name:
                profiles[index] = entry
                break
        else:
            profiles.append(entry)
        self.save()

    def delete_profile(self, name: str) -> bool:
        """Remove a profile by name. True when something was removed."""
        profiles = self._data.setdefault("profiles", [])
        if not isinstance(profiles, list):
            return False
        kept = [
            p for p in profiles
            if not (isinstance(p, dict) and p.get("name") == name)
        ]
        if len(kept) == len(profiles):
            return False
        self._data["profiles"] = kept
        self.save()
        return True
