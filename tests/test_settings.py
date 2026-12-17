"""Machine settings from .env: parsing, ${VAR} expansion, precedence of the environment."""
import os
import subprocess
import sys
from pathlib import Path

from catalog import settings

SRC = str(Path(settings.__file__).resolve().parents[1])


def settings_in_child(env_file, env=None, code="from catalog import settings as s; print(repr(s.get('A')))"):
    """Load settings in a fresh interpreter (they're read once per process)."""
    full = {k: v for k, v in os.environ.items()
            if not k.startswith(("LMC_", "LMC2_")) and k not in ("A", "B", "C", "D", "RCP_USER")}
    full.update({"PYTHONPATH": SRC, "LMC_ENV_FILE": str(env_file), **(env or {})})
    return subprocess.run([sys.executable, "-c", code], env=full, capture_output=True, text=True, check=True).stdout.strip()


def test_values_quotes_comments_and_expansion(tmp_path):
    f = tmp_path / "x.env"
    f.write_text('# a comment\nB="/scratch/me"\nexport A="${B}/repo with space"  # trailing\n'
                 "C='${B} literal'\nD=plain # comment\n")
    code = ("from catalog import settings as s; import os; "
            "print(repr((s.get('A'), os.environ['C'], s.get('D'), s.get('MISSING', 'dflt'))))")
    assert settings_in_child(f, code=code) == repr(("/scratch/me/repo with space", "${B} literal", "plain", "dflt"))


def test_the_environment_wins_over_the_file(tmp_path):
    f = tmp_path / "x.env"
    f.write_text('A="from file"\n')
    assert settings_in_child(f) == repr("from file")
    assert settings_in_child(f, env={"A": "from env"}) == repr("from env")
    assert settings_in_child("none") == repr(None)


def test_paths_resolve_against_the_repository(tmp_path):
    f = tmp_path / "x.env"
    f.write_text('LMC_DB_PATH="data/other.db"\nLMC_DATA_ROOTS="/a:/b::"\n')
    code = ("from catalog import db, settings as s; from training.config import Config; c = Config(); "
            "print(repr((str(db.DB_PATH), s.paths('LMC_DATA_ROOTS'), c.data_root, c.db_path)))")
    out = eval(settings_in_child(f, code=code))
    assert out[0] == str(settings.ROOT / "data" / "other.db") and out[1] == ["/a", "/b"] == out[2]
    assert out[3] == out[0]
