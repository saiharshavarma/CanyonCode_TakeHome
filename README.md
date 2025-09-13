# Agentic Query App for Camera Feeds

## Overview

A small agentic application that answers natural-language questions about a camera feed table plus encoder and decoder context. It parses a question, plans steps with LangGraph, calls small MCP-style tools for data, and returns a clear, colorized terminal answer with a visible plan.

## What It Does

- Understands everyday questions about region, codec, frame rate, resolution, and quality
- Filters and ranks feeds, joins encoder or decoder context, and explains the result
- Prints a step-by-step plan so the grader can trace the logic

## Data Expected

Place files in `./Data` or `./data` or the repo root.

**Required files:**

- `Table_feeds_v2.(csv|xlsx)` with columns:
  `FEED_ID, THEATER, FRRATE, RES_W, RES_H, CODEC, ENCR, LAT_MS, MODL_TAG, CIV_OK`
- `Table_defs_v2.(csv|xlsx)` column dictionary
- `encoder_schema.json` and `decoder_schema.json`
- `encoder_params.json` and `decoder_params.json`

Note: the provided encoder and decoder parameter files are global templates. If you later add per-feed parameter rows, join them on `FEED_ID`.

## How Natural Language Maps To Fields

### Regions

- pacific or pac -> `THEATER == "PAC"`
- europe or eur -> `THEATER == "EUR"`
- conus -> `THEATER == "CONUS"`
- africa or afr -> `THEATER == "AFR"`
- middle east or me -> `THEATER == "ME"`
- arctic or arc -> `THEATER == "ARC"`

### Codec

- h.264, h264, avc -> `CODEC == "H264"`
- h.265, h265, hevc -> `CODEC == "H265"`
- vp9 -> `CODEC == "VP9"`
- av1 -> `CODEC == "AV1"`
- mpeg2 -> `CODEC == "MPEG2"`

### Resolution shortcuts

- 4k or uhd -> `RES_W >= 3840` and `RES_H >= 2160`
- 1080p -> `RES_W >= 1920` and `RES_H >= 1080`
- 720p -> `RES_W >= 1280` and `RES_H >= 720`

### Frame rate phrases

- at least N fps or >= N fps -> `FRRATE >= N`
- at most N fps or under N fps -> `FRRATE <= N`

### Bitrate phrases

- under X Mbps or Kbps -> applied to joined encoder params if a bitrate field exists, keep rows where bitrate <= X

### Task words

- best, top, clarity, quality -> ranking mode plus clarity metric
- drop frames -> adds decoder capability checks

## Clarity Metric

Uses only fields present in the feed table for transparency.

### Components

- MPix per frame: `(RES_W * RES_H) / 1e6` then min-max normalized within the candidate set
- fps term: `min(1, FRRATE / 60)`
- codec bonus: `AV1=1.15, H265=1.10, VP9=1.05, H264=1.00, MPEG2=0.80`

### Final score

- `0.55 * mpix_norm + 0.35 * fps_term + 0.10 * codec_bonus`

## Decoder Drop-frame Rule

A feed is flagged if any condition is true after joining decoder params:

- `RES_W > cap_max_res_w`
- `RES_H > cap_max_res_h`
- `FRRATE > cap_max_fps`

The answer can list which caps were exceeded when present.

## MCP-style Tools

Pure, testable functions with no side effects.

- `get_table_schema()`
- `get_table_rows(limit=100, offset=0)`
- `get_encoder_schema()`, `get_decoder_schema()`
- `get_encoder_params(feed_id)`, `get_decoder_params(feed_id)`
- `filter_rows(conditions, rows=None)` with ops: `eq, ne, lt, lte, gt, gte, in, contains, regex`
- `sort_rows(rows, by, limit=None)`
- `aggregate(rows, metric, group_by=None)`
- `join(rows, on="FEED_ID", with_="encoder"|"decoder")`
- `compute_clarity(rows)`

## LangGraph Plan

**Nodes in order:**

1. `parse_intent`
2. `data_load`
3. `filter_and_join`
4. `compute_metrics`
5. `rank_or_aggregate`
6. `compose_answer`

The application prints the plan for every answer.

## Budget Notes

- Data is cached in memory through `DataLoader`
- Only necessary columns are used per query
- Default top-K is 5 to keep output compact
- No external API calls required

## Setup

Python 3.10 or newer is recommended.

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Requirements file

Minimal `requirements.txt`:

```text
pandas
numpy
langgraph
langchain-core
```

### Project Layout

```text
src/
  agent.py
  main.py
  tools.py
  data_loader.py
Data/           # or data/ or repo root
  Table_feeds_v2.csv
  Table_defs_v2.csv
  encoder_schema.json
  decoder_schema.json
  encoder_params.json
  decoder_params.json
```

### Run

**Interactive REPL:**

```bash
python -m src.main
```

**One-shot:**

```bash
python -m src.main --query "Top 5 camera feeds by clarity in the EUR theater. Explain why."
```

**Batch from a file:**

```bash
python -m src.main --file queries.txt
```

### Demo Prompts

- Which camera IDs cover the PAC theater with the best clarity. Explain why.
- Top 5 camera feeds by clarity in the EUR theater. Explain why.
- List all camera IDs using H.265 with frame rate at least 30 fps in the AFR theater.
- Which decoders are likely to drop frames for 4K feeds at 60 fps. Show the camera IDs and explain.

### Color Control

- Color is enabled by default
- Disable color by setting the environment variable `NO_COLOR=1`

### FAQ

**Output IDs differ from examples**
This is expected if your table contents differ. Ranking is data driven.

**Where is bitrate**
The provided feed table does not include a bitrate field. If you add a per-feed bitrate, extend the tools to incorporate a bits-per-pixel term and keep the existing LangGraph plan unchanged.
