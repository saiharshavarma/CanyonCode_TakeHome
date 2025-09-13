import math
import os
import re
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.tools import CameraTools
from src.data_loader import DataLoader
from src.mcp_client import MCPClient

from langgraph.graph import StateGraph, END


class Color:
    enabled = os.getenv("NO_COLOR", "0") not in ("1", "true", "TRUE")

    @staticmethod
    def _wrap(code: str, s: str) -> str:
        if not Color.enabled:
            return s
        return f"\033[{code}m{s}\033[0m"

    @staticmethod
    def title(s: str) -> str:
        return Color._wrap("92;1", s)

    @staticmethod
    def header(s: str) -> str:
        return Color._wrap("97;1", s)

    @staticmethod
    def ok(s: str) -> str:
        return Color._wrap("92", s)

    @staticmethod
    def warn(s: str) -> str:
        return Color._wrap("93", s)

    @staticmethod
    def info(s: str) -> str:
        return Color._wrap("96", s)

    @staticmethod
    def dim(s: str) -> str:
        return Color._wrap("90", s)

    @staticmethod
    def bold(s: str) -> str:
        return Color._wrap("1", s)


@dataclass
class AppState:
    query_text: str
    intent: Dict[str, Any] = field(default_factory=dict)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    results: List[Dict[str, Any]] = field(default_factory=list)
    plan: List[str] = field(default_factory=list)
    answer: str = ""


_THEATER_SYNONYMS = {
    "pacific": "PAC",
    "pac": "PAC",
    "europe": "EUR",
    "eur": "EUR",
    "conus": "CONUS",
    "africa": "AFR",
    "afr": "AFR",
    "arctic": "ARC",
    "arc": "ARC",
    "middle east": "ME",
    "me": "ME",
}

_CODEC_NORMALIZE = {
    "h.264": "H264",
    "h264": "H264",
    "avc": "H264",
    "h.265": "H265",
    "h265": "H265",
    "hevc": "H265",
    "vp9": "VP9",
    "av1": "AV1",
    "mpeg2": "MPEG2",
}

_RES_ALIASES = {
    "4k": (3840, 2160),
    "uhd": (3840, 2160),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
}


def _parse_number(s: str) -> Optional[float]:
    try:
        return float(s)
    except Exception:
        return None


def _extract_numeric(query: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    m = re.search(r"(?:>=|at least|minimum|min)?\s*(\d+(?:\.\d+)?)\s*fps", query)
    if m:
        v = _parse_number(m.group(1))
        if v is not None:
            out["min_fps"] = v

    m = re.search(r"(?:<=|under|at most|max(?:imum)?)\s*(\d+(?:\.\d+)?)\s*fps", query)
    if m:
        v = _parse_number(m.group(1))
        if v is not None:
            out["max_fps"] = v

    mb = re.search(r"(?:<=|under|at most|max)?\s*(\d+(?:\.\d+)?)\s*mbps", query)
    if mb:
        v = _parse_number(mb.group(1))
        if v is not None:
            out["max_bitrate_kbps"] = int(v * 1000)

    kb = re.search(r"(?:<=|under|at most|max)?\s*(\d+(?:\.\d+)?)\s*kbps", query)
    if kb:
        v = _parse_number(kb.group(1))
        if v is not None:
            out["max_bitrate_kbps"] = int(v)

    wh = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})", query)
    if wh:
        out["min_w"] = max(out.get("min_w", 0), int(wh.group(1)))
        out["min_h"] = max(out.get("min_h", 0), int(wh.group(2)))
    return out


def _parse_intent_from_query(q: str) -> Dict[str, Any]:
    query = q.lower()
    constraints: List[Dict[str, Any]] = []
    need_encoder = False
    need_decoder = False
    metrics: List[str] = []
    top_k = 5

    for phrase, code in _THEATER_SYNONYMS.items():
        if phrase in query:
            constraints.append({"col": "THEATER", "op": "eq", "value": code})
            break

    for phrase, norm in _CODEC_NORMALIZE.items():
        if re.search(rf"\b{re.escape(phrase)}\b", query):
            constraints.append({"col": "CODEC", "op": "eq", "value": norm})
            need_encoder = True
            break

    for alias, (w, h) in _RES_ALIASES.items():
        if alias in query:
            constraints.append({"col": "RES_W", "op": "gte", "value": w})
            constraints.append({"col": "RES_H", "op": "gte", "value": h})

    nums = _extract_numeric(query)
    bitrate_cap = None
    if "min_fps" in nums:
        constraints.append({"col": "FRRATE", "op": "gte", "value": nums["min_fps"]})
    if "max_fps" in nums:
        constraints.append({"col": "FRRATE", "op": "lte", "value": nums["max_fps"]})
    if "min_w" in nums:
        constraints.append({"col": "RES_W", "op": "gte", "value": nums["min_w"]})
    if "min_h" in nums:
        constraints.append({"col": "RES_H", "op": "gte", "value": nums["min_h"]})
    if "max_bitrate_kbps" in nums:
        need_encoder = True
        bitrate_cap = nums["max_bitrate_kbps"]

    wants_rank = any(w in query for w in ["best", "top", "highest", "clarity", "sharp", "quality"])
    task = "rank" if wants_rank else "filter"
    if wants_rank:
        metrics.append("clarity")

    if "drop frames" in query or "decoder" in query:
        need_decoder = True

    return {
        "task": task,
        "constraints": constraints,
        "need_encoder": need_encoder,
        "need_decoder": need_decoder,
        "metrics": metrics,
        "top_k": top_k,
        "bitrate_cap": bitrate_cap,
    }


def make_nodes(mcp_client: MCPClient, tools: CameraTools):
    def parse_intent(state: AppState) -> AppState:
        state.plan.append("parse_intent")
        state.intent = _parse_intent_from_query(state.query_text)
        return state

    def data_load(state: AppState) -> AppState:
        state.plan.append("data_load")
        rows_json = mcp_client.get_table_rows(limit=100)
        state.rows = json.loads(rows_json)
        return state

    def filter_and_join(state: AppState) -> AppState:
        state.plan.append("filter_and_join")
        constraints = state.intent.get("constraints", [])
        if constraints:
            rows_json = mcp_client.filter_rows(constraints, state.rows)
            state.rows = json.loads(rows_json)

        if state.intent.get("need_encoder"):
            rows_json = mcp_client.join_rows(state.rows, on="FEED_ID", with_="encoder")
            state.rows = json.loads(rows_json)
            cap = state.intent.get("bitrate_cap")
            if cap is not None:
                kept = []
                for r in state.rows:
                    enc = r.get("encoder") or {}
                    bps = (
                        enc.get("nominal_bitrate_kbps")
                        or enc.get("target_bitrate_kbps")
                        or enc.get("bitrate_kbps")
                    )
                    if bps is None or float(bps) <= float(cap):
                        kept.append(r)
                state.rows = kept

        if state.intent.get("need_decoder"):
            rows_json = mcp_client.join_rows(state.rows, on="FEED_ID", with_="decoder")
            state.rows = json.loads(rows_json)
        return state

    def compute_metrics(state: AppState) -> AppState:
        state.plan.append("compute_metrics")
        if "clarity" in (state.intent.get("metrics") or []):
            rows_json = mcp_client.compute_clarity(state.rows)
            state.rows = json.loads(rows_json)
        return state

    def rank_or_aggregate(state: AppState) -> AppState:
        state.plan.append("rank_or_aggregate")
        rows = state.rows

        if "drop frames" in state.query_text.lower():
            flagged: List[Dict[str, Any]] = []
            for r in rows:
                decoder = r.get("decoder") or {}
                cap_w = decoder.get("cap_max_res_w", float("inf"))
                cap_h = decoder.get("cap_max_res_h", float("inf"))
                cap_fps = decoder.get("cap_max_fps", float("inf"))
                rw, rh, fps = r.get("RES_W"), r.get("RES_H"), r.get("FRRATE")
                likely = False
                if isinstance(rw, (int, float)) and isinstance(rh, (int, float)) and isinstance(fps, (int, float)):
                    if (rw > cap_w) or (rh > cap_h) or (fps > cap_fps):
                        likely = True
                if likely:
                    flagged.append(r)
            rows = flagged

        if state.intent.get("task") == "rank" and "clarity" in (state.intent.get("metrics") or []):
            rows = rows[: int(state.intent.get("top_k", 5))]

        state.results = rows
        return state

    def _fmt_dims(r: Dict[str, Any]) -> Optional[str]:
        w = r.get("RES_W")
        h = r.get("RES_H")
        if isinstance(w, (int, float)) and isinstance(h, (int, float)) and math.isfinite(w) and math.isfinite(h):
            return f"{int(w)}x{int(h)}"
        return None

    def _fmt_fps(r: Dict[str, Any]) -> Optional[str]:
        fps = r.get("FRRATE")
        if isinstance(fps, (int, float)) and math.isfinite(fps):
            return f"{fps:.3f}" if abs(fps - round(fps)) > 1e-6 else f"{int(round(fps))}"
        return None

    def _render_table(rows: List[Dict[str, Any]], include_clarity: bool) -> List[str]:
        cols = ["FEED_ID", "RES", "FPS", "CODEC"]
        if include_clarity:
            cols += ["clarity", "MPix", "fps_term", "codec_bonus"]

        data = []
        for r in rows:
            res = _fmt_dims(r) or ""
            fps = _fmt_fps(r) or ""
            row = {
                "FEED_ID": str(r.get("FEED_ID", "")),
                "RES": res,
                "FPS": fps,
                "CODEC": str(r.get("CODEC", "")),
            }
            if include_clarity:
                row["clarity"] = f"{float(r.get('clarity', 0)):0.3f}" if "clarity" in r else ""
                row["MPix"] = f"{float(r.get('MPix', 0)):0.2f}" if "MPix" in r else ""
                row["fps_term"] = f"{float(r.get('fps_term', 0)):0.2f}" if "fps_term" in r else ""
                row["codec_bonus"] = f"{float(r.get('codec_bonus', 0)):0.2f}" if "codec_bonus" in r else ""
            data.append(row)

        widths = {c: max(len(c), *(len(str(d.get(c, ""))) for d in data)) for c in cols}

        head = " | ".join(Color.header(c.ljust(widths[c])) for c in cols)
        sep = "-+-".join("-" * widths[c] for c in cols)
        lines = [head, sep]

        for d in data:
            line = " | ".join(str(d.get(c, "")).ljust(widths[c]) for c in cols)
            line = line.replace(d["FEED_ID"].ljust(widths["FEED_ID"]), Color.ok(d["FEED_ID"].ljust(widths["FEED_ID"])), 1)
            lines.append(line)
        return lines

    def compose_answer(state: AppState) -> AppState:
        state.plan.append("compose_answer")
        q = state.query_text.strip()
        rows = state.results

        if not rows and any(c.get("col") == "THEATER" for c in state.intent.get("constraints", [])):
            constraints_wo_theater = [c for c in state.intent["constraints"] if c["col"] != "THEATER"]

            initial_rows = json.loads(mcp_client.get_table_rows(limit=100))
            tmp = json.loads(mcp_client.filter_rows(constraints_wo_theater, initial_rows))

            if state.intent.get("need_encoder"):
                tmp = json.loads(mcp_client.join_rows(tmp, on="FEED_ID", with_="encoder"))
            if "clarity" in (state.intent.get("metrics") or []):
                tmp = json.loads(mcp_client.compute_clarity(tmp))
                tmp = tmp[: int(state.intent.get("top_k", 5))]
            rows = tmp
            state.results = rows

        if not rows:
            state.answer = Color.warn(
                "No feeds matched. Try broadening the region or relaxing codec, fps, or resolution."
            )
            return state

        is_rank = state.intent.get("task") == "rank"
        include_clarity = "clarity" in (state.intent.get("metrics") or [])

        title = f"{'Top results' if is_rank else 'Matching feeds'} - {len(rows)} found"
        out: List[str] = [Color.title(title)]

        out += _render_table(rows[:10], include_clarity)

        explain_bits: List[str] = []
        if include_clarity:
            explain_bits.append(
                "Clarity ranks by normalized resolution in MPix, fps term capped at 60, and a codec bonus."
            )
            explain_bits.append(
                "Codec bonus order used: AV1 > H265 > VP9 > H264 > MPEG2."
            )
        if state.intent.get("bitrate_cap") is not None:
            explain_bits.append(
                f"Bitrate filter applied where available: ≤ {state.intent['bitrate_cap']} kbps. "
                "If bitrate was missing in encoder params the row was kept."
            )
        if explain_bits:
            out.append("")
            out.append(Color.header("Why these results"))
            for b in explain_bits:
                out.append(Color.info(f"- {b}"))

        if state.plan:
            out.append("")
            out.append(Color.header("Plan"))
            out.append(Color.dim(" -> ".join(state.plan)))

        state.answer = "\n".join(out)
        return state

    return parse_intent, data_load, filter_and_join, compute_metrics, rank_or_aggregate, compose_answer



def run_agent(query: str) -> str:
    """
    Execute the LangGraph plan for a single natural-language query and return a formatted answer.
    """
    dl = DataLoader()
    if dl.table_feeds is None:
        dl.load_all()
    tools = CameraTools(dl)
    mcp_client = MCPClient(tools)

    parse_intent, data_load, filter_and_join, compute_metrics, rank_or_aggregate, compose_answer = make_nodes(
        mcp_client, tools
    )

    graph = StateGraph(AppState)
    graph.add_node("parse_intent", parse_intent)
    graph.add_node("data_load", data_load)
    graph.add_node("filter_and_join", filter_and_join)
    graph.add_node("compute_metrics", compute_metrics)
    graph.add_node("rank_or_aggregate", rank_or_aggregate)
    graph.add_node("compose_answer", compose_answer)

    graph.set_entry_point("parse_intent")
    graph.add_edge("parse_intent", "data_load")
    graph.add_edge("data_load", "filter_and_join")
    graph.add_edge("filter_and_join", "compute_metrics")
    graph.add_edge("compute_metrics", "rank_or_aggregate")
    graph.add_edge("rank_or_aggregate", "compose_answer")
    graph.add_edge("compose_answer", END)

    app = graph.compile()
    final = app.invoke(AppState(query_text=query))

    if isinstance(final, dict):
        return str(final.get("answer", ""))
    return getattr(final, "answer", "")



if __name__ == "__main__":
    examples = [
        "Which camera IDs cover the PAC theater with the best clarity?",
        "List feeds using H.265 with frame rate at least 30 fps.",
        "Top 5 feeds by clarity in PAC.",
        "Which decoders are likely to drop frames for 4K feeds at 60 fps?",
        "Show feeds under 2 Mbps and at least 30 fps in the pacific area.",
    ]
    for q in examples:
        print("\nQ:", q)
        print(run_agent(q))