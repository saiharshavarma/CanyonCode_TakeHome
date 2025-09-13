import json
from typing import Any, Dict, List, Optional

from src.tools import CameraTools


class MCPClient:
    """
    A client that shims the CameraTools methods to conform to a generic
    "MCP" (Mission Control Plane) tool-calling interface.

    Each method returns a JSON string as its output.
    Input and output schemas are provided in the docstrings.
    """

    def __init__(self, tools: CameraTools):
        self.tools = tools

    def get_table_rows(self, limit: int = 100, offset: int = 0) -> str:
        """
        Get rows from the main feeds table.
        Input schema:
        {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "default": 100},
                "offset": {"type": "integer", "default": 0}
            }
        }
        Output schema: JSON string of a list of objects.
        """
        result = self.tools.get_table_rows(limit=limit, offset=offset)
        return json.dumps(result)

    def filter_rows(
        self,
        conditions: List[Dict[str, Any]],
        rows: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """
        Filter rows based on a list of conditions.
        Input schema:
        {
            "type": "object",
            "properties": {
                "conditions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "col": {"type": "string"},
                            "op": {"type": "string", "enum": ["eq", "ne", "lt", "lte", "gt", "gte", "in", "contains", "regex"]},
                            "value": {"type": "any"}
                        },
                        "required": ["col", "op", "value"]
                    }
                },
                "rows": {
                    "type": "array",
                    "items": {"type": "object"}
                }
            },
            "required": ["conditions"]
        }
        Output schema: JSON string of a list of objects (filtered rows).
        """
        result = self.tools.filter_rows(conditions=conditions, rows=rows)
        return json.dumps(result)

    def join_rows(self, rows: List[Dict[str, Any]], on: str, with_: str) -> str:
        """
        Attach encoder or decoder params to each row.
        Input schema:
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {"type": "object"}
                },
                "on": {"type": "string"},
                "with_": {"type": "string", "enum": ["encoder", "decoder"]}
            },
            "required": ["rows", "on", "with_"]
        }
        Output schema: JSON string of a list of objects (rows with joined data).
        """
        result = self.tools.join(rows=rows, on=on, with_=with_)
        return json.dumps(result)

    def compute_clarity(self, rows: List[Dict[str, Any]]) -> str:
        """
        Compute a clarity score for each row and sort by it.
        Input schema:
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {"type": "object"}
                }
            },
            "required": ["rows"]
        }
        Output schema: JSON string of a list of objects with clarity scores, sorted descending.
        """
        result = self.tools.compute_clarity(rows=rows)
        return json.dumps(result)

    def top_k(
        self,
        rows: List[Dict[str, Any]],
        by: List[Dict[str, str]],
        limit: Optional[int] = None,
    ) -> str:
        """
        Sort rows by specified columns and return the top k (limit).
        This is a wrapper for sort_rows.
        Input schema:
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {"type": "object"}
                },
                "by": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "col": {"type": "string"},
                            "order": {"type": "string", "enum": ["asc", "desc"]}
                        },
                        "required": ["col"]
                    }
                },
                "limit": {"type": "integer"}
            },
            "required": ["rows", "by"]
        }
        Output schema: JSON string of a list of objects (top k rows).
        """
        result = self.tools.sort_rows(rows=rows, by=by, limit=limit)
        return json.dumps(result)
