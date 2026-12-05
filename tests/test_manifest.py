from __future__ import annotations

import json
import re

from tests.conftest import FIXTURES, ROOT


def _manifest() -> dict:  # type: ignore[type-arg]
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def test_manifest_matches_schema() -> None:
    import jsonschema

    schema = json.loads((FIXTURES / "manifest.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(_manifest(), schema)


def test_manifest_consistency() -> None:
    manifest = _manifest()
    runtime = manifest["runtime"]
    version = manifest["version"]
    assert f"/v{version}/" in runtime["source_url"]
    assert runtime["source_url"].endswith(f"/{runtime['graph_id']}.zip")
    assert runtime["default_model"] in manifest["technical_specifications"]["supported_models"]
    assert not re.search(r"Lorem|OWNER|<[a-z0-9 ]+>|-XX", json.dumps(manifest, ensure_ascii=False))
    from agent import __version__

    assert __version__ == version
