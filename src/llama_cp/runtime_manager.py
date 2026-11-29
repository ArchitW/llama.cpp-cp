"""Install or build llama.cpp: release assets, safe extraction, build commands.

Pure logic only (no Qt, no widgets) so it can be tested without a display.
Linux x86_64/aarch64 precompiled nightlies plus source builds via CMake.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tarfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO = "ggml-org/llama.cpp"
GIT_URL = "https://github.com/ggml-org/llama.cpp.git"
RELEASES_URL = f"https://api.github.com/repos/{REPO}/releases?per_page=10"
USER_AGENT = "llama-control-panel"

BACKENDS = ("cpu", "vulkan", "cuda12", "cuda13", "rocm")
BACKEND_LABELS = {
    "cpu": "CPU",
    "vulkan": "Vulkan",
    "cuda12": "CUDA 12.8",
    "cuda13": "CUDA 13.5",
    "rocm": "ROCm",
}
CUDA_MINIMUMS = {"cuda12": (12, 8), "cuda13": (13, 5)}
BUILD_DISK_GIB = 8.0


class DownloadCancelled(Exception):
    """Raised when a download is cancelled by the user."""


class ExtractionError(Exception):
    """The archive is unsafe or unreadable."""


@dataclass(frozen=True)
class Asset:
    tag: str
    name: str
    url: str
    size: int
    backend: str


@dataclass(frozen=True)
class Step:
    label: str
    argv: tuple[str, ...]
    cwd: Path | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    path: str | None
    hint: str


def arch_tag(machine: str | None = None) -> str:
    machine = (machine or platform.machine()).lower()
    if machine in ("x86_64", "amd64"):
        return "x64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return machine


def _asset_pattern(backend: str, arch: str) -> re.Pattern[str]:
    tail = rf"{re.escape(arch)}\.tar\.gz$"
    if backend == "cpu":
        return re.compile(rf"^llama-b\d+-bin-ubuntu-{tail}")
    if backend == "vulkan":
        return re.compile(rf"^llama-b\d+-bin-ubuntu-vulkan-{tail}")
    if backend == "cuda12":
        return re.compile(rf"^llama-b\d+-bin-ubuntu-cuda-12\.8-{tail}")
    if backend == "cuda13":
        return re.compile(rf"^llama-b\d+-bin-ubuntu-cuda-13\.5-{tail}")
    if backend == "rocm":
        return re.compile(rf"^llama-b\d+-bin-ubuntu-rocm-[\d.]+-{tail}")
    raise ValueError(f"unknown backend: {backend}")


def select_asset(assets: list[dict], backend: str, arch: str | None = None) -> Asset | None:
    """Pick the Linux asset for a backend and CPU architecture, if present."""
    arch = arch or arch_tag()
    pattern = _asset_pattern(backend, arch)
    for asset in assets:
        name = asset.get("name", "")
        # cudart-* bundles are the CUDA runtime, not the program.
        if name.startswith("cudart-"):
            continue
        if pattern.match(name):
            return Asset(
                tag=asset.get("tag", ""),
                name=name,
                url=asset.get("browser_download_url", ""),
                size=int(asset.get("size", 0)),
                backend=backend,
            )
    return None


def pick_release(releases: list[dict], backend: str, arch: str | None = None) -> Asset | None:
    """Newest release that actually carries a matching asset.

    The newest tagged release can have no binaries at all (only nightly tags
    carry Linux assets), so iterating beats trusting releases[0].
    """
    for release in releases:
        assets = release.get("assets") or []
        found = select_asset(assets, backend, arch)
        if found is not None:
            return Asset(
                tag=release.get("tag_name", found.tag),
                name=found.name,
                url=found.url,
                size=found.size,
                backend=backend,
            )
    return None


def fetch_releases(token: str = "", opener=None) -> list[dict]:
    """GitHub releases JSON, newest first. Raises RuntimeError with a usable message."""
    import json

    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(RELEASES_URL, headers=headers)
    try:
        with (opener or urllib.request.urlopen)(request, timeout=30) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            raise RuntimeError(
                "GitHub rate limit reached (403). Wait an hour and try again."
            ) from exc
        raise RuntimeError(f"GitHub returned HTTP {exc.code} while listing releases.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Cannot reach GitHub: {exc}") from exc


def download(url: str, destination: Path, progress=None, cancelled=None, opener=None) -> None:
    """Stream a file to `destination` via a .part file; delete it on cancel."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with (opener or urllib.request.urlopen)(request, timeout=60) as response, partial.open("wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if cancelled is not None and cancelled():
                    raise DownloadCancelled()
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
    except DownloadCancelled:
        partial.unlink(missing_ok=True)
        raise
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, destination)


def _member_is_safe(member: tarfile.TarInfo) -> bool:
    name = member.name
    if os.path.isabs(name):
        return False
    if ".." in Path(name).parts:
        return False
    if member.issym() or member.islnk():
        target = member.linkname
        if os.path.isabs(target):
            return False
        resolved = os.path.normpath(os.path.join(os.path.dirname(name), target))
        return not resolved.startswith("..")
    return True


def safe_extract(archive: Path, destination: Path) -> Path:
    """Extract a tarball into destination, refusing path traversal.

    Returns the single top-level directory when the archive has one.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(archive) as bundle:
            members = bundle.getmembers()
            unsafe = [m.name for m in members if not _member_is_safe(m)]
            if unsafe:
                raise ExtractionError(f"refusing to extract unsafe paths: {unsafe[:3]}")
            try:
                bundle.extractall(destination, filter="data")
            except TypeError:  # Python < 3.12 has no filter= argument
                bundle.extractall(destination)
    except (tarfile.TarError, OSError) as exc:
        raise ExtractionError(f"cannot extract {Path(archive).name}: {exc}") from exc

    tops = {Path(m.name).parts[0] for m in members if Path(m.name).parts}
    if len(tops) == 1:
        candidate = destination / next(iter(tops))
        if candidate.is_dir():
            return candidate
    return destination


def find_server_binary(directory: Path) -> Path | None:
    """Locate llama-server inside an extracted release or a build tree."""
    directory = Path(directory)
    preferred = directory / "llama-server"
    if preferred.is_file():
        return preferred
    for candidate in sorted(directory.rglob("llama-server")):
        if candidate.is_file():
            return candidate
    return None


def probe_version(binary: str | Path, timeout: float = 15.0) -> str:
    """Run `<binary> --version` and return its first meaningful line."""
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"cannot run: {exc}"
    output = (result.stdout or "") + (result.stderr or "")
    for line in output.splitlines():
        if line.strip():
            return line.strip()
    return f"exit code {result.returncode}, no output"


def nvidia_cuda_version(text: str | None = None) -> tuple[int, int] | None:
    """CUDA version advertised by nvidia-smi, or None when there is no NVIDIA GPU."""
    if text is None:
        try:
            text = subprocess.run(
                ["nvidia-smi"], capture_output=True, text=True, timeout=10
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", text)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def recommend_backend(cuda: tuple[int, int] | None, vulkan_available: bool = False) -> str:
    if cuda is not None:
        if cuda >= CUDA_MINIMUMS["cuda13"]:
            return "cuda13"
        if cuda >= CUDA_MINIMUMS["cuda12"]:
            return "cuda12"
    if vulkan_available:
        return "vulkan"
    return "cpu"


def vulkan_available() -> bool:
    """A Vulkan loader plus any installed ICD is enough to run a Vulkan build."""
    if shutil.which("vulkaninfo"):
        return True
    return any(Path("/usr/share/vulkan/icd.d").glob("*.json"))


def detect_backend() -> tuple[str, str]:
    """Best backend for this machine, plus a one-line reason for the user."""
    cuda = nvidia_cuda_version()
    if cuda is not None:
        version = f"{cuda[0]}.{cuda[1]}"
        backend = recommend_backend(cuda)
        if backend == "cuda13":
            return backend, f"nvidia-smi reports CUDA {version} — selected CUDA 13.5"
        if backend == "cuda12":
            return backend, f"nvidia-smi reports CUDA {version} — selected CUDA 12.8"
        return backend, f"nvidia-smi reports CUDA {version}, older than 12.8 — selected CPU"
    if vulkan_available():
        return "vulkan", "No CUDA driver found, but Vulkan is installed — selected Vulkan"
    return "cpu", "No CUDA or Vulkan runtime found — selected CPU"


def check_tools(backend: str) -> list[Tool]:
    """Tools needed to build from source. Nothing here installs anything."""
    def find(*names: str) -> str | None:
        for name in names:
            path = shutil.which(name)
            if path:
                return path
        return None

    tools = [
        Tool("git", find("git"), "sudo apt-get install git"),
        Tool("cmake", find("cmake"), "sudo apt-get install cmake"),
        Tool("C++ compiler", find("c++", "g++", "clang++"), "sudo apt-get install build-essential"),
    ]
    if backend in ("cuda12", "cuda13"):
        tools.append(Tool("nvcc", find("nvcc"), "install the CUDA toolkit from NVIDIA"))
    if backend == "vulkan":
        tools.append(
            Tool("glslc", find("glslc"), "sudo apt-get install libvulkan-dev glslc spirv-headers")
        )
    if backend == "rocm":
        tools.append(Tool("hipcc", find("hipcc"), "install ROCm from AMD"))
    return tools


def build_plan(source_dir: Path, backend: str, jobs: int | None = None) -> list[Step]:
    source_dir = Path(source_dir)
    build_dir = source_dir / "build"
    jobs = jobs or os.cpu_count() or 4
    configure = ["cmake", "-S", str(source_dir), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"]
    if backend in ("cuda12", "cuda13"):
        configure.append("-DGGML_CUDA=ON")
    elif backend == "vulkan":
        configure.append("-DGGML_VULKAN=ON")
    elif backend == "rocm":
        configure.append("-DGGML_HIP=ON")
    elif backend != "cpu":
        raise ValueError(f"unknown backend: {backend}")
    return [
        Step("Configure", tuple(configure), source_dir),
        Step(
            "Compile",
            ("cmake", "--build", str(build_dir), "--config", "Release", "-j", str(jobs)),
            source_dir,
        ),
    ]


def clone_step(source_dir: Path) -> Step:
    source_dir = Path(source_dir)
    return Step(
        "Clone llama.cpp",
        ("git", "clone", "--depth", "1", GIT_URL, str(source_dir)),
        source_dir.parent,
    )


def update_steps(source_dir: Path) -> list[Step]:
    source_dir = Path(source_dir)
    return [
        Step(
            "Fetch master",
            ("git", "-C", str(source_dir), "fetch", "--depth", "1", "origin", "master"),
        ),
        Step(
            "Reset to origin/master",
            ("git", "-C", str(source_dir), "reset", "--hard", "origin/master"),
        ),
    ]


def commits_behind(source_dir: Path) -> int:
    """How many commits origin/master is ahead of the local checkout.

    Assumes `git fetch` has already run. Raises RuntimeError on a git failure.
    """
    result = subprocess.run(
        ["git", "-C", str(source_dir), "rev-list", "--count", "HEAD..origin/master"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"git rev-list failed: {message or 'unknown error'}")
    return int(result.stdout.strip() or 0)


def free_space_gib(path: Path) -> float:
    """Free space at the nearest existing parent of `path`, in GiB."""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except OSError:
        return 0.0


def release_install_dir(root: Path, asset: Asset, arch: str | None = None) -> Path:
    arch = arch or arch_tag()
    return Path(root) / "releases" / f"{asset.tag}-{asset.backend}-{arch}"


def source_dir(root: Path) -> Path:
    """The llama.cpp checkout for an install folder.

    If the folder itself is already a llama.cpp checkout (a git repo or a
    CMakeLists.txt), use it directly; otherwise use `<root>/llama.cpp`.
    """
    root = Path(root)
    if (root / ".git").exists() or (root / "CMakeLists.txt").is_file():
        return root
    return root / "llama.cpp"
