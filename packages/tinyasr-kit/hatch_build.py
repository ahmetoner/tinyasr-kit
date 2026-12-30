"""Builds the TinyASR library and puts it into the wheel. Requires cargo, and git unless building from the sdist."""

import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

# When changing the commit, also run scripts/update_models.py so that the models match the library
TINYASR_REPOSITORY = "https://github.com/dkaraush/tinyasr.git"
TINYASR_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"

LIBRARY = {"win32": "tinyasr.dll", "darwin": "libtinyasr.dylib"}.get(sys.platform, "libtinyasr.so")


class NativeLibraryHook(BuildHookInterface):
    def initialize(self, version, build_data):
        source = Path(self.root, "native")
        if self.target_name == "sdist":
            fetch_source(source)
            return
        library = Path(self.root, "src", "tinyasr_kit", LIBRARY)
        if os.getenv("TINYASR_LIBRARY"):
            shutil.copyfile(os.environ["TINYASR_LIBRARY"], library)
        else:
            fetch_source(source)
            subprocess.run(
                ["cargo", "rustc", "--release", "--lib", "--features", "c-api", "--crate-type", "cdylib"],
                cwd=source, check=True,
            )  # fmt: skip
            shutil.copyfile(source / "target" / "release" / LIBRARY, library)
        # The library does not depend on the Python version, only on the platform
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{platform_tag()}"


def platform_tag() -> str:
    # A universal macOS Python reports universal2, but cargo only builds for the current architecture
    name = sysconfig.get_platform().replace("universal2", platform.machine())
    return name.replace("-", "_").replace(".", "_")


def fetch_source(directory: Path):
    """Downloads the sources without the more than 1 GB of models in the repository."""
    marker = directory / ".commit"
    is_sdist = (directory / "Cargo.toml").exists() and not (directory / ".git").exists()
    if is_sdist or (marker.exists() and marker.read_text() == TINYASR_COMMIT):
        return

    def git(*arguments):
        subprocess.run(["git", *arguments], cwd=directory, check=True)

    shutil.rmtree(directory / ".git", ignore_errors=True)
    directory.mkdir(exist_ok=True)
    git("init", "-q")
    git("remote", "add", "origin", TINYASR_REPOSITORY)
    git("sparse-checkout", "set", "--no-cone", "/Cargo.toml", "/LICENSE", "/include/", "/src/")
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", TINYASR_COMMIT)
    git("checkout", "-q", "--force", "FETCH_HEAD")
    marker.write_text(TINYASR_COMMIT)
