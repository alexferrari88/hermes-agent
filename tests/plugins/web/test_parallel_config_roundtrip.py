"""Exercise persisted mode settings across clean CLI/provider processes."""

import json
import os
from pathlib import Path
import subprocess
import sys


def test_parallel_mode_config_roundtrip(tmp_path):
    root = Path(__file__).resolve().parents[3]
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "LANG", "TZ"}}
    env.update(HOME=str(tmp_path), HERMES_HOME=str(tmp_path / "profile"), PYTHONPATH=str(root))
    set_result = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "config", "set", "web.parallel_search_mode", "turbo"],
        cwd=root, env=env, capture_output=True, text=True, timeout=30,
    )
    assert set_result.returncode == 0, set_result.stderr
    assert not (tmp_path / "profile" / ".env").exists() or "PARALLEL_SEARCH_MODE" not in (tmp_path / "profile" / ".env").read_text()
    probe = subprocess.run(
        [sys.executable, "-c", "import json; from plugins.web.parallel.provider import _resolve_search_mode; print(json.dumps(_resolve_search_mode()))"],
        cwd=root, env=env, capture_output=True, text=True, timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    assert json.loads(probe.stdout) == "turbo"
