from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    package_dir: Path
    templates_dir: Path
    static_dir: Path
    data_dir: Path
    uploads_dir: Path
    runs_dir: Path
    max_upload_mb: int = 2048


PACKAGE_DIR = Path(__file__).resolve().parent
BASE_DIR = PACKAGE_DIR.parent

SETTINGS = Settings(
    base_dir=BASE_DIR,
    package_dir=PACKAGE_DIR,
    templates_dir=PACKAGE_DIR / "templates",
    static_dir=PACKAGE_DIR / "static",
    data_dir=BASE_DIR / "scrna_studio_data",
    uploads_dir=BASE_DIR / "scrna_studio_data" / "uploads",
    runs_dir=BASE_DIR / "scrna_studio_data" / "runs",
)


def ensure_directories() -> None:
    for path in (
        SETTINGS.templates_dir,
        SETTINGS.static_dir,
        SETTINGS.data_dir,
        SETTINGS.uploads_dir,
        SETTINGS.runs_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)


ensure_directories()

