"""Runtime manager logic: asset selection, safe extraction, build plans, download.

Pure functions only — no Qt, no network (file:// URLs and local tarballs).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import check, finish  # noqa: E402
from llama_cp.runtime_manager import (  # noqa: E402
    Asset,
    DownloadCancelled,
    ExtractionError,
    arch_tag,
    build_plan,
    check_tools,
    clone_step,
    download,
    find_server_binary,
    free_space_gib,
    nvidia_cuda_version,
    pick_release,
    probe_version,
    recommend_backend,
    release_install_dir,
    safe_extract,
    select_asset,
    source_dir,
    update_steps,
)

TMP = Path(tempfile.mkdtemp(prefix="rt-mgr-"))


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - wrong exception type is a failure
        return False
    return False


def release(tag, assets):
    return {"tag_name": tag, "assets": assets}


def asset(name, tag="b1", size=123, url="https://example.invalid/x"):
    return {"name": name, "tag": tag, "size": size, "browser_download_url": url}


# -- arch_tag -----------------------------------------------------------

check("arch: x86_64 -> x64", arch_tag("x86_64") == "x64")
check("arch: amd64 -> x64", arch_tag("amd64") == "x64")
check("arch: aarch64 -> arm64", arch_tag("aarch64") == "arm64")
check("arch: unknown passthrough", arch_tag("riscv64") == "riscv64")

# -- select_asset -------------------------------------------------------

cpu = [asset("llama-b1-bin-ubuntu-x64.tar.gz", tag="b1")]
vulcan = [asset("llama-b1-bin-ubuntu-vulkan-x64.tar.gz")]
cuda12 = [asset("llama-b1-bin-ubuntu-cuda-12.8-x64.tar.gz")]
cuda13 = [asset("llama-b1-bin-ubuntu-cuda-13.5-x64.tar.gz")]
rocm = [asset("llama-b1-bin-ubuntu-rocm-6.4-x64.tar.gz")]

cpu_pick = select_asset(cpu, "cpu", "x64")
check("select: cpu", cpu_pick is not None and cpu_pick.name.endswith("ubuntu-x64.tar.gz"))
check("select: vulkan", select_asset(vulcan, "vulkan", "x64") is not None)
check("select: cuda12", select_asset(cuda12, "cuda12", "x64") is not None)
check("select: cuda13", select_asset(cuda13, "cuda13", "x64") is not None)
check("select: rocm", select_asset(rocm, "rocm", "x64") is not None)
check("select: wrong arch -> None", select_asset(cpu, "cpu", "arm64") is None)
check("select: wrong backend -> None", select_asset(cpu, "vulkan", "x64") is None)
cudart_skipped = select_asset([asset("cudart-12.8-x64.tar.gz"), *cpu], "cpu", "x64")
check(
    "select: skips cudart bundle",
    cudart_skipped is not None and cudart_skipped.name.startswith("llama-b"),
)
check("select: unknown backend raises", _raises(lambda: select_asset(cpu, "bogus", "x64"), ValueError))

# -- pick_release -------------------------------------------------------

releases = [
    release("b2", []),  # newest tag carries no binaries
    release("b1", cpu),
]
picked = pick_release(releases, "cpu", "x64")
check("pick: skips empty release", picked is not None and picked.tag == "b1")
check("pick: none when nothing matches", pick_release([release("b2", [])], "cpu", "x64") is None)

# -- safe_extract -------------------------------------------------------


def make_tar(path, entries):
    with tarfile.open(path, "w") as bundle:
        for entry in entries:
            bundle.add(*entry) if isinstance(entry, tuple) else bundle.add(entry)


def make_payload_dir(name="payload"):
    root = TMP / name
    (root / "llama-b1").mkdir(parents=True, exist_ok=True)
    binary = root / "llama-b1" / "llama-server"
    binary.write_text("#!/bin/sh\necho 'version: test-build (commit deadbeef)'\n")
    binary.chmod(0o755)
    return root


payload = make_payload_dir()
good_tar = TMP / "good.tar.gz"
with tarfile.open(good_tar, "w:gz") as bundle:
    bundle.add(payload / "llama-b1", arcname="llama-b1")

dest = TMP / "extract-good"
result = safe_extract(good_tar, dest)
check("extract: returns single top dir", result == dest / "llama-b1")
check("extract: binary present", (result / "llama-server").is_file())
check("extract: executable bit kept", os.access(result / "llama-server", os.X_OK))

bad_tar = TMP / "bad.tar"
with tarfile.open(bad_tar, "w") as bundle:
    info = tarfile.TarInfo("../evil.txt")
    data = b"owned"
    info.size = len(data)
    bundle.addfile(info, __import__("io").BytesIO(data))
check(
    "extract: rejects traversal",
    _raises(lambda: safe_extract(bad_tar, TMP / "extract-bad"), ExtractionError),
)

link_tar = TMP / "link.tar"
with tarfile.open(link_tar, "w") as bundle:
    info = tarfile.TarInfo("top/link")
    info.type = tarfile.SYMTYPE
    info.linkname = "../../etc/passwd"
    bundle.addfile(info)
check(
    "extract: rejects escaping symlink",
    _raises(lambda: safe_extract(link_tar, TMP / "extract-link"), ExtractionError),
)

# -- find_server_binary -------------------------------------------------

check("find: direct child", find_server_binary(dest / "llama-b1") == dest / "llama-b1" / "llama-server")
check("find: nested", find_server_binary(dest) is not None)
check("find: none", find_server_binary(TMP / "empty") is None)

# -- build_plan ---------------------------------------------------------

cpu_plan = build_plan(TMP / "src", "cpu", jobs=4)
check("plan: two steps", [s.label for s in cpu_plan] == ["Configure", "Compile"])
check("plan: cpu has no gpu flag", all("GGML_CUDA" not in a for a in cpu_plan[0].argv))
check("plan: jobs passed", "4" in cpu_plan[1].argv)
cuda_plan = build_plan(TMP / "src", "cuda12")
check("plan: cuda flag", "-DGGML_CUDA=ON" in cuda_plan[0].argv)
check("plan: vulkan flag", "-DGGML_VULKAN=ON" in build_plan(TMP / "src", "vulkan")[0].argv)
check("plan: rocm flag", "-DGGML_HIP=ON" in build_plan(TMP / "src", "rocm")[0].argv)
check("plan: unknown raises", _raises(lambda: build_plan(TMP / "src", "bogus"), ValueError))

clone = clone_step(TMP / "root" / "llama.cpp")
check("clone: shallow", "--depth" in clone.argv and "1" in clone.argv)
check("clone: cwd is parent", clone.cwd == TMP / "root")
updates = update_steps(TMP / "src")
check("update: fetch then reset", len(updates) == 2 and "reset" in updates[1].argv)

# -- commits_behind (real git) -----------------------------------------

from llama_cp.runtime_manager import commits_behind  # noqa: E402


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def has_git() -> bool:
    return subprocess.run(["git", "--version"], capture_output=True).returncode == 0


if has_git():
    remote = TMP / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    seed = TMP / "seed"
    seed.mkdir()
    git("init", "-b", "master", cwd=seed)
    git("config", "user.email", "t@t", cwd=seed)
    git("config", "user.name", "t", cwd=seed)
    (seed / "f.txt").write_text("one")
    git("add", "f.txt", cwd=seed)
    git("commit", "-m", "one", cwd=seed)
    git("remote", "add", "origin", str(remote), cwd=seed)
    git("push", "origin", "master", cwd=seed)

    local = TMP / "local"
    git("clone", str(remote), str(local), cwd=TMP)
    git("config", "user.email", "t@t", cwd=local)
    git("config", "user.name", "t", cwd=local)
    check("behind: fresh clone is level", commits_behind(local) == 0)

    (seed / "f.txt").write_text("two")
    git("commit", "-am", "two", cwd=seed)
    git("push", "origin", "master", cwd=seed)
    check("behind: stale clone still level", commits_behind(local) == 0)
    git("fetch", "origin", "master", cwd=local)
    check("behind: one new commit after fetch", commits_behind(local) == 1)
else:
    check("behind: git unavailable (skipped)", True)

check(
    "behind: non-repo raises",
    _raises(lambda: commits_behind(TMP / "not-a-repo"), RuntimeError),
)

# -- detection helpers --------------------------------------------------

check("cuda: parse", nvidia_cuda_version("NVIDIA-SMI\nCUDA Version: 13.2\n") == (13, 2))
check("cuda: none", nvidia_cuda_version("no gpu here") is None)
check("cuda: empty", nvidia_cuda_version("") is None)
check("recommend: 13.5 -> cuda13", recommend_backend((13, 5)) == "cuda13")
check("recommend: 13.2 -> cuda12", recommend_backend((13, 2)) == "cuda12")
check("recommend: 12.8 -> cuda12", recommend_backend((12, 8)) == "cuda12")
check("recommend: 12.7 -> cpu", recommend_backend((12, 7)) == "cpu")
check("recommend: none -> cpu", recommend_backend(None) == "cpu")
check("recommend: vulkan fallback", recommend_backend(None, vulkan_available=True) == "vulkan")

tools = check_tools("cuda12")
names = {t.name for t in tools}
check("tools: git/cmake/compiler", {"git", "cmake", "C++ compiler"} <= names)
check("tools: cuda adds nvcc", "nvcc" in names)
check("tools: cpu has no nvcc", "nvcc" not in {t.name for t in check_tools("cpu")})
check("tools: vulkan adds glslc", "glslc" in {t.name for t in check_tools("vulkan")})

root = TMP / "root"
check("paths: install dir", release_install_dir(root, Asset("b1", "n", "u", 0, "cpu"), "x64").parts[-1] == "b1-cpu-x64")
check("paths: source dir", source_dir(root) == root / "llama.cpp")

# A folder that is already a llama.cpp checkout is used directly.
repo = TMP / "repo"
(repo / ".git").mkdir(parents=True)
(repo / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n")
check("paths: git checkout used directly", source_dir(repo) == repo)
plain = TMP / "plain"
plain.mkdir()
(plain / "CMakeLists.txt").write_text("cmake_minimum_required(VERSION 3.20)\n")
check("paths: cmake-only used directly", source_dir(plain) == plain)
check("paths: plain folder nests", source_dir(TMP / "emptyroot") == TMP / "emptyroot" / "llama.cpp")
check("space: free > 0", free_space_gib(TMP) > 0)

# -- probe_version ------------------------------------------------------

check("probe: reads version line", "test-build" in probe_version(result / "llama-server"))
check("probe: missing binary", "cannot run" in probe_version(TMP / "nope"))

# -- download -----------------------------------------------------------

payload_bytes = b"x" * (2 * 1024 * 1024 + 7)
src_file = TMP / "payload.bin"
src_file.write_bytes(payload_bytes)

ok_dest = TMP / "downloads" / "ok.bin"
download(src_file.as_uri(), ok_dest)
check("download: file written", ok_dest.read_bytes() == payload_bytes)
check("download: no .part left", not ok_dest.with_suffix(ok_dest.suffix + ".part").exists())

cancel_dest = TMP / "downloads" / "cancel.bin"
state = {"n": 0}


def cancel_after_first():
    state["n"] += 1
    return state["n"] > 1


check(
    "download: cancel raises",
    _raises(
        lambda: download(src_file.as_uri(), cancel_dest, cancelled=cancel_after_first),
        DownloadCancelled,
    ),
)
check("download: cancel leaves no file", not cancel_dest.exists())
check("download: cancel removes .part", not cancel_dest.with_suffix(cancel_dest.suffix + ".part").exists())

err_dest = TMP / "downloads" / "err.bin"
check(
    "download: missing source raises",
    _raises(lambda: download((TMP / "missing.bin").as_uri(), err_dest), Exception),
)
check("download: error removes .part", not err_dest.with_suffix(err_dest.suffix + ".part").exists())

finish()