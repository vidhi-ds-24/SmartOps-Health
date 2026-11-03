"""Project paths and global settings.

Everything that touches the filesystem resolves paths through here, so notebooks,
the CLI, tests, and the dashboard all agree on where data lives.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    data: Path = field(
        default_factory=lambda: Path(os.getenv("SMARTOPS_DATA_DIR", PROJECT_ROOT / "data"))
    )

    @property
    def raw(self) -> Path:
        """Untouched downloads. Never edited by hand."""
        return self.data / "raw"

    @property
    def interim(self) -> Path:
        """Cleaned / typed data, one file per source."""
        return self.data / "interim"

    @property
    def processed(self) -> Path:
        """Model-ready tables (features, census series)."""
        return self.data / "processed"

    def ensure(self) -> None:
        for p in (self.raw, self.interim, self.processed):
            p.mkdir(parents=True, exist_ok=True)


PATHS = Paths()

# One seed for every stochastic component (splits, model initialization)
# so results in the README are reproducible.
RANDOM_SEED = 42
