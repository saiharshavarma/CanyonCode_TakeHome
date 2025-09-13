import os
import json
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import pandas as pd


class DataLoader:
    """
    Minimal data loader with light validation and type coercions.

    After load_all(), the following attributes are populated:
      - encoder_schema: dict
      - decoder_schema: dict
      - encoder_params: dict
      - decoder_params: dict
      - table_defs: pd.DataFrame
      - table_feeds: pd.DataFrame
      - feed_id_col: str | None   (detected primary key, typically 'FEED_ID')

    """

    def __init__(self, data_path: Optional[str] = None) -> None:
        bases: List[Path] = []
        if data_path:
            bases.append(Path(data_path))
        envp = os.getenv("DATA_PATH")
        if envp:
            bases.append(Path(envp))
        bases += [Path("./Data"), Path("./data"), Path("."), Path("/mnt/data")]
        self.base_candidates: List[Path] = [p for p in bases if p.exists()]

        if not self.base_candidates:
            self.base_candidates = [Path(data_path or "/mnt/data")]

        self.encoder_schema: Optional[Dict[str, Any]] = None
        self.decoder_schema: Optional[Dict[str, Any]] = None
        self.encoder_params: Optional[Dict[str, Any]] = None
        self.decoder_params: Optional[Dict[str, Any]] = None
        self.table_defs: Optional[pd.DataFrame] = None
        self.table_feeds: Optional[pd.DataFrame] = None

        self.feed_id_col: Optional[str] = None


    def load_all(self) -> None:
        """Load all artifacts into memory, coerce basic dtypes, and validate."""
        self.encoder_schema = self._read_json_first(["encoder_schema.json"])
        self.decoder_schema = self._read_json_first(["decoder_schema.json"])
        self.encoder_params = self._read_json_first(["encoder_params.json"])
        self.decoder_params = self._read_json_first(["decoder_params.json"])

        self.table_defs = self._read_table_first(["Table_defs_v2.csv", "Table_defs_v2.xlsx"])
        self.table_feeds = self._read_table_first(["Table_feeds_v2.csv", "Table_feeds_v2.xlsx"])

        self.feed_id_col = self._detect_feed_id_col(self.table_feeds)
        self._coerce_numeric(self.table_feeds, ["FRRATE", "RES_W", "RES_H", "LAT_MS"])

        self._sanity_check()

    def feeds_shape(self) -> Tuple[int, int]:
        assert self.table_feeds is not None, "Call load_all() first"
        return self.table_feeds.shape

    def defs_shape(self) -> Optional[Tuple[int, int]]:
        return None if self.table_defs is None else self.table_defs.shape

    def reload(self) -> None:
        """Clear caches and reload from disk."""
        self.encoder_schema = None
        self.decoder_schema = None
        self.encoder_params = None
        self.decoder_params = None
        self.table_defs = None
        self.table_feeds = None
        self.feed_id_col = None
        self.load_all()

    def _read_json_first(self, names: List[str]) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for name in names:
            p = self._find_first(name)
            if p and p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception as e:
                    last_err = e
        if last_err:
            raise last_err
        raise FileNotFoundError(f"Could not locate any of: {names} under {self.base_candidates}")

    def _read_table_first(self, names: List[str]) -> pd.DataFrame:
        last_err: Optional[Exception] = None
        for name in names:
            p = self._find_first(name)
            if p and p.exists():
                try:
                    if p.suffix.lower() == ".csv":
                        return pd.read_csv(p)
                    if p.suffix.lower() in {".xlsx", ".xls"}:
                        return pd.read_excel(p)
                except Exception as e:
                    last_err = e
        if last_err:
            raise last_err
        raise FileNotFoundError(f"Could not locate any of: {names} under {self.base_candidates}")

    def _find_first(self, filename: str) -> Optional[Path]:
        for base in self.base_candidates:
            cand = base / filename
            if cand.exists():
                return cand
        return None

    def _detect_feed_id_col(self, df: pd.DataFrame) -> Optional[str]:
        for cand in ["FEED_ID", "feed_id", "FeedID", "ID", "id", "camera_id"]:
            if cand in df.columns:
                return cand
        return None

    def _coerce_numeric(self, df: pd.DataFrame, cols: List[str]) -> None:
        for c in cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

    def _sanity_check(self) -> None:
        """Prints light diagnostics. Non-fatal."""
        if self.table_feeds is None:
            raise RuntimeError("table_feeds not loaded")

        if self.feed_id_col:
            try:
                dup = int(self.table_feeds[self.feed_id_col].duplicated().sum())
                if dup > 0:
                    print(f"[DataLoader] Warning: {dup} duplicate {self.feed_id_col} values detected")
            except Exception:
                pass

        expected = ["THEATER", "FRRATE", "RES_W", "RES_H", "CODEC"]
        for col in expected:
            if col not in self.table_feeds.columns:
                print(f"[DataLoader] Info: column '{col}' not found in feeds table")

        try:
            r, c = self.table_feeds.shape
        except Exception:
            pass

        if self.table_defs is not None:
            try:
                r, c = self.table_defs.shape
            except Exception:
                pass


if __name__ == "__main__":
    dl = DataLoader()
    dl.load_all()
    print("feed_id_col:", dl.feed_id_col)
    print("feeds_shape:", dl.feeds_shape())
    if dl.table_feeds is not None:
        print(dl.table_feeds.head())