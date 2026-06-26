"""Shared state store — written by Streamlit, read by the MCP server.

Pipeline results are serialised to STATE_FILE as JSON after every run.
The MCP server reads this file to serve up-to-date data without needing
to couple directly to the Streamlit process.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# State file lives next to this module so both processes can find it.
STATE_FILE = Path(__file__).parent / ".pipeline_state.json"


def save_state(artifacts: Dict[str, Any]) -> None:
    """Serialise pipeline artifacts to STATE_FILE.

    Called by Streamlit immediately after a successful pipeline run.
    DataFrames are converted to records lists; non-serialisable objects
    are skipped gracefully.
    """
    import pandas as pd

    def _serialise(obj: Any) -> Any:
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient="records")
        if isinstance(obj, (pd.Timestamp, datetime)):
            return str(obj)
        if isinstance(obj, float) and (obj != obj):  # NaN
            return None
        return obj

    state: Dict[str, Any] = {"_saved_at": datetime.now().isoformat()}
    for key, val in artifacts.items():
        try:
            # DataFrames → list of records
            import pandas as pd
            if isinstance(val, pd.DataFrame):
                state[key] = val.to_dict(orient="records")
            else:
                # Quick JSON round-trip to catch non-serialisable values
                state[key] = json.loads(json.dumps(val, default=str))
        except Exception:
            pass  # skip un-serialisable entries

    STATE_FILE.write_text(json.dumps(state, indent=2, default=str))


def load_state() -> Optional[Dict[str, Any]]:
    """Load the last saved pipeline state.  Returns None if no state exists."""
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return None


def state_exists() -> bool:
    return STATE_FILE.exists()
