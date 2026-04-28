"""Dynamic resource acquisition and cleanup for autonomous pipeline.

Handles downloading models from HuggingFace, installing pip packages,
and cleaning up all acquired resources after processing completes.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Directory for dynamically downloaded models
_DYNAMIC_MODELS_DIR = Path("models/_dynamic")


@dataclass
class AcquiredResource:
    """Tracks a single acquired resource for later cleanup."""

    type: str  # "pip_package", "huggingface_model", "torch_hub_model"
    identifier: str
    path: Path | None = None
    loaded_object: Any = None


@dataclass
class ResourceInventory:
    """Tracks all resources acquired during an autonomous pipeline run."""

    resources: list[AcquiredResource] = field(default_factory=list)
    installed_packages: list[str] = field(default_factory=list)
    model_paths: list[Path] = field(default_factory=list)
    loaded_models: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "total_resources": len(self.resources),
            "pip_packages": self.installed_packages,
            "model_files": [str(p) for p in self.model_paths],
            "loaded_models": list(self.loaded_models.keys()),
        }


class ResourceManager:
    """Dynamically acquire and release ML resources."""

    def __init__(self) -> None:
        _DYNAMIC_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._inventory = ResourceInventory()

    @property
    def inventory(self) -> ResourceInventory:
        return self._inventory

    # ── Pip packages ─────────────────────────────────────────────

    async def install_package(
        self, package: str, version: str | None = None,
    ) -> bool:
        """Install a pip package.  Returns True on success."""
        spec = f"{package}=={version}" if version else package
        logger.info("resource_install_pip package=%s", spec)
        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "pip", "install",
                "--quiet", "--no-input", spec,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=120,
                )
            except asyncio.TimeoutError:
                proc.kill()
                logger.warning("resource_pip_timeout package=%s", spec)
                return False
            if proc.returncode == 0:
                self._inventory.installed_packages.append(package)
                self._inventory.resources.append(
                    AcquiredResource(type="pip_package", identifier=package),
                )
                logger.info("resource_pip_installed package=%s", spec)
                return True
            logger.warning(
                "resource_pip_failed package=%s stderr=%s",
                spec, stderr.decode()[:500],
            )
            return False
        except Exception:
            logger.exception("resource_pip_error package=%s", spec)
            return False

    # ── HuggingFace models ───────────────────────────────────────

    async def download_huggingface_model(
        self, repo_id: str, filename: str | None = None,
    ) -> Path | None:
        """Download a model from HuggingFace Hub.  Returns local path."""
        logger.info("resource_download_hf repo=%s file=%s", repo_id, filename)
        try:
            def _download() -> str:
                from huggingface_hub import hf_hub_download
                local = str(
                    _DYNAMIC_MODELS_DIR / repo_id.replace("/", "_"),
                )
                # If an explicit filename is given, use it directly
                if filename:
                    return hf_hub_download(
                        repo_id=repo_id, filename=filename,
                        local_dir=local,
                    )
                # Try common model filenames in priority order
                slug = repo_id.split("/")[-1]
                candidates = [
                    "best.pt", "model.pt", f"{slug}.pt",
                    "pytorch_model.bin", "model.safetensors",
                ]
                for fname in candidates:
                    try:
                        return hf_hub_download(
                            repo_id=repo_id, filename=fname,
                            local_dir=local,
                        )
                    except Exception:
                        continue
                raise FileNotFoundError(
                    f"No suitable model file in HF repo {repo_id}",
                )

            path_str = await asyncio.wait_for(
                asyncio.to_thread(_download), timeout=300,
            )
            path = Path(path_str)
            self._inventory.model_paths.append(path)
            self._inventory.resources.append(
                AcquiredResource(
                    type="huggingface_model", identifier=repo_id, path=path,
                ),
            )
            logger.info("resource_hf_downloaded repo=%s path=%s", repo_id, path)
            return path
        except Exception:
            logger.exception("resource_hf_failed repo=%s", repo_id)
            return None

    # ── Torch Hub models ─────────────────────────────────────────

    async def download_torch_hub_model(
        self, repo: str, model_name: str, **kwargs: Any,
    ) -> Any | None:
        """Load a model from PyTorch Hub."""
        logger.info(
            "resource_download_torch_hub repo=%s model=%s", repo, model_name,
        )
        try:
            def _load():
                import torch
                return torch.hub.load(repo, model_name, **kwargs)

            model = await asyncio.wait_for(
                asyncio.to_thread(_load), timeout=300,
            )
            key = f"{repo}/{model_name}"
            self._inventory.loaded_models[key] = model
            self._inventory.resources.append(
                AcquiredResource(
                    type="torch_hub_model",
                    identifier=key,
                    loaded_object=model,
                ),
            )
            logger.info(
                "resource_torch_hub_loaded repo=%s model=%s", repo, model_name,
            )
            return model
        except Exception:
            logger.exception(
                "resource_torch_hub_failed repo=%s model=%s", repo, model_name,
            )
            return None

    # ── Cleanup ──────────────────────────────────────────────────

    async def cleanup(self) -> dict[str, Any]:
        """Release all acquired resources and free memory."""
        summary: dict[str, Any] = {
            "models_unloaded": 0,
            "files_deleted": 0,
            "packages_count": len(self._inventory.installed_packages),
            "errors": [],
        }

        # Unload models from memory
        for key in list(self._inventory.loaded_models):
            try:
                del self._inventory.loaded_models[key]
                summary["models_unloaded"] += 1
            except Exception as exc:
                summary["errors"].append(f"unload {key}: {exc}")
        self._inventory.loaded_models.clear()

        # Delete downloaded model files
        for path in self._inventory.model_paths:
            try:
                if path.is_file():
                    path.unlink()
                    summary["files_deleted"] += 1
                elif path.is_dir():
                    shutil.rmtree(path)
                    summary["files_deleted"] += 1
            except Exception as exc:
                summary["errors"].append(f"delete {path}: {exc}")
        self._inventory.model_paths.clear()

        # Clean dynamic models directory
        if _DYNAMIC_MODELS_DIR.exists():
            for child in _DYNAMIC_MODELS_DIR.iterdir():
                try:
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                    summary["files_deleted"] += 1
                except Exception as exc:
                    summary["errors"].append(f"cleanup {child}: {exc}")

        # Force garbage collection + clear GPU cache
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except ImportError:
            pass

        self._inventory.resources.clear()
        self._inventory.installed_packages.clear()

        logger.info(
            "resource_cleanup_complete models=%d files=%d errors=%d",
            summary["models_unloaded"],
            summary["files_deleted"],
            len(summary["errors"]),
        )
        return summary
