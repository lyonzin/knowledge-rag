"""GH #330: a torn index_metadata.pickle is a damaged HNSW segment; every other failure stays unverified.

Chroma reports the offset of the first bad byte, so no exact string can match twice. The wording tests pin what the
probe accepts. The canary tests tear a real segment and fail when a Chroma release rewords the error; never fake them.
"""

import os
import pickle
import platform
import shutil
import subprocess
import sys

import pytest

from mcp_server import _preflight_probe, preflight
from mcp_server._preflight_probe import _classify, _Outcome

CHILD_TIMEOUT = 90
COLLECTION = "collection_330"
# Chroma 1.5.9: the layers count() wraps around the detail when it opens a persisted segment.
BACKFILL = "Error executing plan: Error sending backfill request to compactor: "
WRAPPER = BACKFILL + "Error constructing hnsw segment reader: Error creating hnsw segment reader: "
PICKLE = "Error deserializing pickle file: "
HNSW = "Error loading hnsw index"
NUL_OPCODE = r"eval error at offset 25748: unsupported opcode '\0'"  # the issue's case: valid prefix, then NULs
# I/O failures as Chroma 1.5.9 worded them on Windows. Opening and reading the pickle use different prefixes.
FILE_IN_USE = "The process cannot access the file because it is being used by another process. (os error 32)"
RANGE_LOCKED = (
    "The process cannot access the file because another process has locked a portion of the file. (os error 33)"
)

DAMAGED = {
    "bare-hnsw-load": HNSW,
    "wrapped-hnsw-load": WRAPPER + HNSW,
    "empty-file": WRAPPER + PICKLE + "eval error at offset 0: EOF while parsing",
    "truncated": WRAPPER + PICKLE + "eval error at offset 21456: EOF while parsing",
    "nul-opcode": WRAPPER + PICKLE + NUL_OPCODE,
    "random-opcode": WRAPPER + PICKLE + "eval error at offset 1: unsupported opcode 'D'",
    "missing-field": WRAPPER + PICKLE + "decoding error: missing field `total_elements_added`",
    "invalid-length": WRAPPER + PICKLE + "decoding error: invalid length 3, expected struct IdMap with 6 elements",
    "invalid-type": WRAPPER + PICKLE + 'decoding error: invalid type: string "x", expected usize',
}
# The environment, an unknown wrapper or an unanchored match: the repair moves the whole index, so these fail closed.
NOT_DAMAGED = {
    "empty": "",
    "prefixed-hnsw-load": "Permission denied: " + HNSW,
    "prefixed-pickle-wording": "Permission denied: " + PICKLE + "eval error at offset 1: EOF while parsing",
    "prefixed-wrapper": "Permission denied: " + WRAPPER + HNSW,
    "doubled-wrapper": WRAPPER + WRAPPER + HNSW,
    "hnsw-load-with-suffix": WRAPPER + HNSW + ": Permission denied",
    "bare-hnsw-load-with-suffix": HNSW + ": Permission denied",
    "pickle-behind-text": WRAPPER + "Permission denied: " + PICKLE + "eval error at offset 1: EOF while parsing",
    # Chroma never words the pickle detail without the wrapper, so a bare one is not evidence of damage.
    "bare-pickle-wording": PICKLE + "eval error at offset 1: EOF while parsing",
    "open-failure": WRAPPER + "Error opening pickle file: Access is denied. (os error 5)",
    "open-file-in-use": WRAPPER + "Error opening pickle file: " + FILE_IN_USE,
    "io-error-while-deserializing": WRAPPER + PICKLE + RANGE_LOCKED,
    "empty-detail": WRAPPER + PICKLE,
    "unknown-wrapper": BACKFILL + PICKLE + "eval error at offset 1: EOF while parsing",
}


@pytest.mark.parametrize("message", list(DAMAGED.values()), ids=list(DAMAGED))
def test_given_wording_about_the_bytes_when_classifying_then_the_segment_is_damaged(message):
    damaged = _preflight_probe._is_damaged_segment(message)

    assert damaged is True


@pytest.mark.parametrize("message", list(NOT_DAMAGED.values()), ids=list(NOT_DAMAGED))
def test_given_any_other_wording_when_classifying_then_the_segment_is_not_damaged(message):
    damaged = _preflight_probe._is_damaged_segment(message)

    assert damaged is False


# Boundary: a fake chromadb in a fresh child, so the production exception check and access guard run without Rust.
FAKE_CHROMA = """
import types
chroma = types.ModuleType('chromadb')
errors = types.ModuleType('chromadb.errors')
class NotFoundError(Exception): pass
class InternalError(Exception): pass
def raise_in_handler(exc):
    try:
        raise OSError('boom')
    except OSError:
        raise exc
class Store:
    def __init__(self, path): pass
    def get_collection(self, **kwargs): return self
    def count(self): raise {raised}
errors.NotFoundError, errors.InternalError = NotFoundError, InternalError
chroma.PersistentClient = Store
sys.modules.update({{'chromadb': chroma, 'chromadb.errors': errors}})
"""
TORN = repr(WRAPPER + PICKLE + NUL_OPCODE)


@pytest.fixture
def fake_index(tmp_path, monkeypatch):
    chroma = tmp_path / "index"
    chroma.mkdir()
    (chroma / "chroma.sqlite3").write_bytes(b"old database")
    (tmp_path / "index_metadata.json").write_bytes(b"old catalog")
    monkeypatch.setattr(preflight.config, "data_dir", tmp_path)
    monkeypatch.setattr(preflight.config, "chroma_dir", chroma)
    monkeypatch.setattr(preflight, "PROBE_RETRY_DELAY_SECONDS", 0)
    return preflight._capture_target()


def _fake_count_raises(monkeypatch, raised):
    monkeypatch.setattr(preflight, "_PROBE_BODY", FAKE_CHROMA.format(raised=raised) + preflight._PROBE_BODY)


def test_given_a_torn_pickle_in_count_when_running_preflight_then_the_index_moves_aside(fake_index, monkeypatch):
    _fake_count_raises(monkeypatch, f"InternalError({TORN})")

    repaired = preflight.run_preflight()

    moved = (fake_index.data_dir / "backups").glob("auto-repair-*/chroma_db.hnsw/chroma.sqlite3")
    assert (repaired, [p.read_bytes() for p in moved]) == (True, [b"old database"])


@pytest.mark.parametrize(
    "raised",
    [
        f"RuntimeError({TORN})",
        f"InternalError({TORN}) from PermissionError('denied')",
        f"raise_in_handler(InternalError({TORN}))",
    ],
    ids=["wrong-exception-type", "chained-cause", "implicit-context"],
)
def test_given_the_torn_text_on_a_foreign_exception_when_running_preflight_then_nothing_moves(
    fake_index, monkeypatch, raised
):
    _fake_count_raises(monkeypatch, raised)

    with pytest.raises(RuntimeError, match="Could not verify"):
        preflight.run_preflight()

    # The log proves the fake child reached count() and raised; a child that died earlier would also refuse.
    log = (fake_index.data_dir / "preflight.log").read_text(encoding="utf-8", errors="replace")
    still_in_place = (fake_index.chroma_dir / "chroma.sqlite3").read_bytes() == b"old database"
    assert "unsupported opcode" in log and still_in_place and not (fake_index.data_dir / "backups").exists()


# Canary: real Chroma. A segment write cut short leaves the pickle at EOF, NUL-filled, or valid but misshapen.
# If a Chroma upgrade rewords the error these fail and the failure report shows the new wording (stderr). CI installs
# the newest Chroma that `chromadb>=1.4.0` allows, so the first run after such a release is the one that fails.
SEED = """
import sys
import chromadb
client = chromadb.PersistentClient(path=sys.argv[1])
collection = client.create_collection(
    sys.argv[2], embedding_function=None, configuration={"hnsw": {"batch_size": 2, "sync_threshold": 2}}
)
collection.add(ids=["a", "b", "c"], embeddings=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
"""
TEARS = {
    "empty": lambda raw: b"",  # an in-place rewrite stopped before its first byte
    "truncated": lambda raw: raw[: len(raw) // 2],
    "nul-filled": lambda raw: raw[: len(raw) * 6 // 10].ljust(len(raw), b"\0"),
    "wrong-structure": lambda raw: pickle.dumps([1, 2, 3], protocol=2),
}


@pytest.fixture(scope="module")
def chroma_template(tmp_path_factory):
    """Seed once: batch_size/sync_threshold 2 make Chroma persist index_metadata.pickle after three adds."""
    template = tmp_path_factory.mktemp("template") / "chroma"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "ANONYMIZED_TELEMETRY": "False"}
    subprocess.run(
        [sys.executable, "-I", "-c", SEED, str(template), COLLECTION],
        env=env,
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=CHILD_TIMEOUT,
    )
    return template


@pytest.fixture
def real_index(tmp_path, monkeypatch, chroma_template):
    data, chroma = tmp_path / "data", tmp_path / "chroma"
    data.mkdir()
    shutil.copytree(chroma_template, chroma)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")
    monkeypatch.setattr(preflight.config, "data_dir", data)
    monkeypatch.setattr(preflight.config, "chroma_dir", chroma)
    monkeypatch.setattr(preflight.config, "collection_name", COLLECTION)
    monkeypatch.setattr(preflight, "PROBE_RETRY_DELAY_SECONDS", 0)
    return preflight._capture_target()


def _segment_file(target, name):
    found = list(target.chroma_dir.glob(f"*/{name}"))
    assert len(found) == 1, f"Chroma no longer persists one {name} per segment: {found}"
    return found[0]


def _tear(target, tear):
    pickle_file = _segment_file(target, "index_metadata.pickle")
    torn = tear(pickle_file.read_bytes())
    pickle_file.write_bytes(torn)
    return torn


def test_given_an_intact_segment_when_probing_then_it_is_verified(real_index):
    done = preflight._probe_chroma(real_index, CHILD_TIMEOUT)

    assert _classify(real_index, done) is _Outcome.VERIFIED, done.stderr[-1500:]


@pytest.mark.parametrize("tear", list(TEARS.values()), ids=list(TEARS))
def test_given_a_torn_pickle_when_probing_real_chroma_then_it_is_a_damaged_segment(real_index, tear):
    _tear(real_index, tear)

    done = preflight._probe_chroma(real_index, CHILD_TIMEOUT)

    assert _classify(real_index, done) is _Outcome.HNSW, done.stderr[-1500:]


@pytest.mark.xfail(
    sys.platform == "darwin" and platform.machine() == "x86_64",
    reason="Chroma 1.5.9 x86_64 macOS build counts without loading the HNSW header, so the probe reads it "
    "as verified: no move happens (safe side), and this damage is not auto-repaired on Intel Macs",
    strict=True,
)
def test_given_an_emptied_hnsw_header_when_probing_real_chroma_then_it_is_a_damaged_segment(real_index):
    _segment_file(real_index, "header.bin").write_bytes(b"")  # the older wording, "Error loading hnsw index"

    done = preflight._probe_chroma(real_index, CHILD_TIMEOUT)

    assert _classify(real_index, done) is _Outcome.HNSW, done.stderr[-1500:]


def test_given_a_pickle_unreadable_for_io_reasons_when_probing_real_chroma_then_no_move_is_authorized(real_index):
    pickle_file = _segment_file(real_index, "index_metadata.pickle")
    pickle_file.unlink()
    pickle_file.mkdir()  # an I/O failure, not damaged bytes

    done = preflight._probe_chroma(real_index, CHILD_TIMEOUT)

    outcome = _classify(real_index, done)
    if sys.platform == "win32":  # measured with Chroma 1.5.9: "Error opening pickle file: Access is denied"
        assert outcome is _Outcome.UNVERIFIED and "pickle file" in done.stderr, done.stderr[-1500:]
    else:  # not measured: the directory may read as EISDIR or be tolerated; either way no move is authorized
        assert outcome not in (_Outcome.HNSW, _Outcome.NATIVE), done.stderr[-1500:]


def test_given_a_nul_filled_pickle_when_running_preflight_then_the_index_moves_aside(real_index):
    torn = _tear(real_index, TEARS["nul-filled"])

    repaired = preflight.run_preflight(CHILD_TIMEOUT)

    kept = (real_index.data_dir / "backups").glob("auto-repair-*/chroma_db.hnsw/*/index_metadata.pickle")
    assert (repaired, [p.read_bytes() for p in kept], real_index.chroma_dir.exists()) == (True, [torn], False)
