"""Generate the REST contract plus standalone WebSocket payload types."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app import app
from backend.contracts import LogEvent

schema = app.openapi()
for model in (LogEvent,):
    body = model.model_json_schema(ref_template="#/components/schemas/{model}")
    schema["components"]["schemas"].update(body.pop("$defs", {}))
    schema["components"]["schemas"][model.__name__] = body
(ROOT / "docs/openapi.json").write_text(
    json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
