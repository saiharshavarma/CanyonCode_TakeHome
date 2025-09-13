import re
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np

from src.data_loader import DataLoader


class CameraTools:
    """
    Thin, testable wrappers over the local data artifacts. No side effects.
    """

    def __init__(self, dl: DataLoader):
        self.dl = dl
        if getattr(self.dl, "table_feeds", None) is None:
            self.dl.load_all()

        self._feeds_df: pd.DataFrame = self.dl.table_feeds.copy()

        for c in ("FRRATE", "RES_W", "RES_H"):
            if c in self._feeds_df.columns:
                self._feeds_df[c] = pd.to_numeric(self._feeds_df[c], errors="coerce")

    def get_table_schema(self) -> Dict[str, Any]:
        cols = []
        for c in self._feeds_df.columns:
            dtype = str(self._feeds_df[c].dtype)
            cols.append({"name": c, "dtype": dtype})
        return {"columns": cols}

    def get_table_rows(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        df = self._feeds_df.iloc[offset : offset + limit]
        return df.to_dict(orient="records")

    def get_encoder_schema(self) -> Dict[str, Any]:
        return self.dl.encoder_schema

    def get_decoder_schema(self) -> Dict[str, Any]:
        return self.dl.decoder_schema

    def get_encoder_params(self, feed_id: str) -> Dict[str, Any]:
        """
        The uploaded encoder_params.json is a single global template.
        Return that object for any feed_id. If you later add per-feed rows, swap logic here.
        """
        return self.dl.encoder_params

    def get_decoder_params(self, feed_id: str) -> Dict[str, Any]:
        """
        The uploaded decoder_params.json is a single global template.
        Return that object for any feed_id. If you later add per-feed rows, swap logic here.
        """
        return self.dl.decoder_params

    def filter_rows(
        self,
        conditions: List[Dict[str, Any]],
        rows: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        conditions: list of {col, op, value}
          op in {eq, ne, lt, lte, gt, gte, in, contains, regex}
        rows: optional pre-filtered rows to operate on
        """
        df = pd.DataFrame(rows) if rows is not None else self._feeds_df.copy()

        for cond in conditions or []:
            col = cond.get("col")
            op = cond.get("op")
            val = cond.get("value")

            if col not in df.columns:
                continue

            series = df[col]
            if op in {"lt", "lte", "gt", "gte"}:
                series = pd.to_numeric(series, errors="coerce")
                val = pd.to_numeric(val, errors="coerce")

            if op == "eq":
                df = df[series == val]
            elif op == "ne":
                df = df[series != val]
            elif op == "lt":
                df = df[series < val]
            elif op == "lte":
                df = df[series <= val]
            elif op == "gt":
                df = df[series > val]
            elif op == "gte":
                df = df[series >= val]
            elif op == "in":
                if not isinstance(val, (list, tuple, set)):
                    val = [val]
                df = df[series.isin(val)]
            elif op == "contains":
                df = df[series.astype(str).str.contains(str(val), na=False, case=False)]
            elif op == "regex":
                try:
                    pat = re.compile(str(val), flags=re.IGNORECASE)
                    df = df[series.astype(str).str.contains(pat, na=False)]
                except re.error:
                    pass
            else:
                pass

        return df.to_dict(orient="records")

    def sort_rows(
        self,
        rows: List[Dict[str, Any]],
        by: List[Dict[str, str]],
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        by: list of {col: str, order: "asc" | "desc"}
        """
        if not rows:
            return rows
        df = pd.DataFrame(rows).copy()
        cols = [b["col"] for b in by]
        asc = [(b.get("order", "asc").lower() != "desc") for b in by]
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="ignore")
        df = df.sort_values(cols, ascending=asc, kind="mergesort")
        if limit is not None:
            df = df.head(limit)
        return df.to_dict(orient="records")

    def aggregate(
        self,
        rows: List[Dict[str, Any]],
        metric: Dict[str, str],
        group_by: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        metric: {"fn": "count|sum|mean|max|min", "col": "<column name>"}
        group_by: optional list of column names
        """
        if not rows:
            return []
        df = pd.DataFrame(rows).copy()

        fn = (metric.get("fn") or "count").lower()
        col = metric.get("col")

        if group_by:
            g = df.groupby(group_by, dropna=False)
            if fn == "count":
                out = g.size().reset_index(name="value")
            elif fn == "sum":
                out = g[col].sum(numeric_only=True).reset_index(name="value")
            elif fn == "mean":
                out = g[col].mean(numeric_only=True).reset_index(name="value")
            elif fn == "max":
                out = g[col].max(numeric_only=True).reset_index(name="value")
            elif fn == "min":
                out = g[col].min(numeric_only=True).reset_index(name="value")
            else:
                out = g.size().reset_index(name="value")
        else:
            if fn == "count":
                value = int(len(df))
            elif fn == "sum":
                value = float(pd.to_numeric(df[col], errors="coerce").sum())
            elif fn == "mean":
                value = float(pd.to_numeric(df[col], errors="coerce").mean())
            elif fn == "max":
                value = pd.to_numeric(df[col], errors="coerce").max()
                value = None if pd.isna(value) else float(value)
            elif fn == "min":
                value = pd.to_numeric(df[col], errors="coerce").min()
                value = None if pd.isna(value) else float(value)
            else:
                value = int(len(df))
            out = pd.DataFrame([{"value": value}])

        return out.to_dict(orient="records")

    def join(self, rows: List[Dict[str, Any]], on: str, with_: str) -> List[Dict[str, Any]]:
        """
        Attach encoder or decoder params to each row.
        Current data has global templates. If you later add per-feed params,
        change this to a keyed join on `on` (typically FEED_ID).
        """
        if not rows:
            return rows
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            if with_ == "encoder":
                item["encoder"] = self.dl.encoder_params
            elif with_ == "decoder":
                item["decoder"] = self.dl.decoder_params
            out.append(item)
        return out

    def compute_clarity(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Compute a transparent clarity score using only table fields available today:
          - MPix from RES_W * RES_H
          - fps_term = min(1, FRRATE / 60)
          - codec_bonus: H265 > AV1 > VP9 > H264 > MPEG2 (proxy for efficiency)
        Final score = 0.55*mpix_norm + 0.35*fps_term + 0.10*codec_bonus
        Returns rows sorted by clarity desc with fields: clarity, MPix, fps_term, codec_bonus.
        """
        if not rows:
            return []

        df = pd.DataFrame(rows).copy()

        for c in ("RES_W", "RES_H", "FRRATE"):
            if c not in df.columns:
                df[c] = np.nan

        df["RES_W"] = pd.to_numeric(df["RES_W"], errors="coerce")
        df["RES_H"] = pd.to_numeric(df["RES_H"], errors="coerce")
        df["FRRATE"] = pd.to_numeric(df["FRRATE"], errors="coerce")

        df["MPix"] = (df["RES_W"].fillna(0) * df["RES_H"].fillna(0)) / 1e6

        df["fps_term"] = np.minimum(1.0, df["FRRATE"].fillna(0) / 60.0)

        codec_bonus = {"H264": 1.00, "H265": 1.10, "AV1": 1.15, "VP9": 1.05, "MPEG2": 0.80}
        df["CODEC"] = df.get("CODEC", pd.Series([""] * len(df))).astype(str).str.upper()
        df["codec_bonus"] = df["CODEC"].map(codec_bonus).fillna(1.00)

        mmin = float(df["MPix"].min())
        mmax = float(df["MPix"].max())
        denom = (mmax - mmin) if (mmax - mmin) > 0 else 1.0
        df["mpix_norm"] = (df["MPix"] - mmin) / denom

        df["clarity"] = 0.55 * df["mpix_norm"] + 0.35 * df["fps_term"] + 0.10 * df["codec_bonus"]

        df = df.sort_values("clarity", ascending=False)

        return df.to_dict(orient="records")