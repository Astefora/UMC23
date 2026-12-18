"""Storage, export and local download management for rasters and vectors."""

from __future__ import annotations

from datetime import datetime
import hashlib
import io
import json
import logging
from pathlib import Path
import random
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import zipfile

from .satellite import _ee

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2

PRODUCTS_DDL = f"""
CREATE TABLE IF NOT EXISTS products (
    product_id              TEXT PRIMARY KEY,
    theme                   TEXT,
    product_type            TEXT,
    sensor                  TEXT,
    mission                 TEXT,
    period                  TEXT,
    start_date              TEXT,
    end_date                TEXT,
    year                    INTEGER,
    gee_collection          TEXT,
    local_path              TEXT,
    drive_path              TEXT,
    crs                     TEXT,
    resolution              REAL,
    bands                   TEXT,
    band_combination        TEXT,
    processing_date         TEXT,
    status                  TEXT,
    checksum                TEXT,
    quality                 TEXT,
    configuration_version   TEXT,
    model_version           TEXT,
    metadata_json           TEXT,
    file_size_mb            REAL,
    task_id                 TEXT,
    drive_task_id           TEXT,
    schema_version          INTEGER DEFAULT {SCHEMA_VERSION},
    created_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at              TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
"""

COLUMNS = (
    "product_id",
    "theme",
    "product_type",
    "sensor",
    "mission",
    "period",
    "start_date",
    "end_date",
    "year",
    "gee_collection",
    "local_path",
    "drive_path",
    "crs",
    "resolution",
    "bands",
    "band_combination",
    "processing_date",
    "status",
    "checksum",
    "quality",
    "configuration_version",
    "model_version",
    "metadata_json",
    "file_size_mb",
    "task_id",
    "drive_task_id",
)


class ProductCatalog:
    """SQLite product catalogue."""

    def __init__(self, project_root, config):
        self.config = config
        catalog_path = Path(project_root) / str(
            config.get("storage.catalog.path", "metadata/catalog.sqlite")
        )
        catalog_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = catalog_path
        with self._connect() as conn:
            self._initialise(conn)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _initialise(self, conn: sqlite3.Connection) -> None:
        conn.execute(PRODUCTS_DDL)
        conn.commit()

    def register(self, product_id: str, metadata: Dict[str, Any]) -> str:
        payload = dict(metadata)
        payload["product_id"] = product_id
        payload.setdefault("status", "DOWNLOADED")
        payload.setdefault(
            "processing_date", datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        bands = payload.get("bands", [])
        values = []
        for column in COLUMNS:
            if column == "bands":
                values.append(
                    json.dumps(
                        bands if isinstance(bands, (list, tuple)) else []
                    )
                )
            elif column == "metadata_json":
                values.append(json.dumps(payload, default=str))
            else:
                values.append(payload.get(column))

        placeholders = ", ".join("?" for _ in COLUMNS)
        updates = ", ".join(
            f"{c}=excluded.{c}" for c in COLUMNS if c != "product_id"
        )

        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO products ({', '.join(COLUMNS)}) VALUES ({placeholders})
                ON CONFLICT(product_id) DO UPDATE SET {updates},
                    updated_at=CURRENT_TIMESTAMP
                """,
                values,
            )
        return product_id

    def get(self, product_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM products WHERE product_id=?", (product_id,)
            ).fetchone()
        return dict(row) if row else None

    def list(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM products ORDER BY year, product_id"
            ).fetchall()
        return [dict(r) for r in rows]


def checksum(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"{algorithm}:{digest.hexdigest()}"


class LocalDownloadManager:
    """Fast write of Earth Engine rasters to local GeoTIFF files."""

    def __init__(self, project_root, config, catalog: ProductCatalog):
        self.project_root = Path(project_root)
        self.config = config
        self.catalog = catalog
        self.outputs_dir = self.project_root / str(
            config.get("storage.local.base_path", "outputs")
        )

    def directory_for(self, theme: str, sensor: Optional[str] = None) -> Path:
        structure = self.config.get("storage.local.structure", {}) or {}
        base = self.outputs_dir / str(structure.get(theme, theme))
        if theme == "satellite" and sensor:
            base = base / str(sensor).lower()
        base.mkdir(parents=True, exist_ok=True)
        return base

    def path_for(
        self, product_id: str, theme: str, sensor: Optional[str] = None
    ) -> Path:
        return self.directory_for(theme, sensor) / f"{product_id}.tif"

    def download(
        self,
        product_id: str,
        image,
        theme: str,
        sensor: Optional[str] = None,
        year: Optional[int] = None,
        scale: int = 30,
        crs: Optional[str] = None,
        geometry=None,
        force: bool = False,
    ) -> str:
        target = self.path_for(product_id, theme, sensor)

        # Quick Skip if already on disk
        if not force and target.exists() and target.stat().st_size > 1024:
            return str(target)

        target.parent.mkdir(parents=True, exist_ok=True)
        crs = crs or self.config.get("export.crs", "EPSG:32637")
        region = geometry if geometry is not None else image.geometry()
        img_to_dl = (
            image.clip(region).toFloat()
            if region is not None
            else image.toFloat()
        )

        # Try scale -> fallback to 60m only if a 22-band index stack is oversized
        scales_to_try = [scale, 60] if scale < 60 else [scale]

        for s in scales_to_try:
            params = {"scale": s, "crs": crs, "format": "GEO_TIFF"}
            if region is not None:
                params["region"] = region

            try:
                url = img_to_dl.getDownloadURL(params)
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0"}
                )

                # Polite retry for transient GEE throttles
                for attempt in range(1, 4):
                    try:
                        with urllib.request.urlopen(req, timeout=120) as resp:
                            content = resp.read()
                            if content.startswith(b"PK\x03\x04"):
                                with zipfile.ZipFile(io.BytesIO(content)) as z:
                                    tif_names = [
                                        n
                                        for n in z.namelist()
                                        if n.lower().endswith((".tif", ".tiff"))
                                    ]
                                    target.write_bytes(
                                        z.read(tif_names[0])
                                        if tif_names
                                        else z.read(z.namelist()[0])
                                    )
                            else:
                                target.write_bytes(content)
                        break
                    except urllib.error.HTTPError as err:
                        if err.code in (429, 503) and attempt < 3:
                            time.sleep(2.0 * attempt + random.uniform(0.5, 1.5))
                        else:
                            raise

                # Successfully written
                record = {
                    "theme": theme,
                    "product_type": "raster",
                    "sensor": sensor,
                    "year": year,
                    "local_path": str(target),
                    "crs": crs,
                    "resolution": s,
                    "status": "DOWNLOADED",
                    "checksum": checksum(target),
                    "file_size_mb": round(target.stat().st_size / 1e6, 3),
                }
                self.catalog.register(product_id, record)
                return str(target)

            except Exception as exc:
                if "Total request size" in str(exc) and s != scales_to_try[-1]:
                    continue  # Retry at 60m
                raise exc

        raise RuntimeError(f"Failed to download {product_id}")