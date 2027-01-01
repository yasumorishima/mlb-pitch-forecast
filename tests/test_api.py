"""The API function on the published model (release `model-latest`), called over HTTP as a visitor would."""
import copy
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "serve" / "api"))
import predict as api  # noqa: E402


@pytest.fixture(scope="module")
def url():
    api.handler.log_message = lambda *a: None
    server = HTTPServer(("127.0.0.1", 0), api.handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/api/predict"
    server.shutdown()


def call(url, body=None):
    data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=90) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def example(**change):
    return {**copy.deepcopy(api.EXAMPLE), **change}


def check_answer(a):
    p = a["probabilities"]
    assert list(p) == api.sv.CLASSES and len(p) == 9
    assert all(0 <= v <= 1 for v in p.values())
    assert sum(p.values()) == pytest.approx(1, abs=1e-5)
    assert a["most_likely"] == max(p, key=p.get)
    assert a["data_through"] >= "2026-09-27"


def test_get_answers_its_own_example(url):
    code, a = call(url)
    assert code == 200
    check_answer(a["example_response"])
    code, again = call(url, a["example_request"])
    assert code == 200 and again == a["example_response"]


def test_the_situation_changes_the_answer(url):
    a = call(url, example())[1]["probabilities"]
    b = call(url, example(balls=3, strikes=0))[1]["probabilities"]
    assert max(abs(a[c] - b[c]) for c in a) > 0.05


def test_unknown_players_still_get_an_answer(url):
    code, a = call(url, example(pitcher=1, batter=2))
    assert code == 200 and a["known"] == {"pitcher": False, "batter": False}
    check_answer(a)


PITCH = {"type": "FF", "balls": 0, "strikes": 0, "stand": "R", "at_bat": 42}


@pytest.mark.parametrize("body", [
    b"not json", b"[]", b"5", {"balls": 1},
    example(balls=4), example(strikes=3), example(outs=3), example(inning=0), example(pitch_number=0),
    example(tto=0), example(top="yes"), example(stand="S"), example(p_throws=None),
    example(outs=float("inf")), example(score_diff=float("nan")), example(pitcher="x"),
    example(game_pitches="FF"), example(game_pitches=[{**PITCH, "speed": "fast"}]),
    example(game_pitches=[{k: v for k, v in PITCH.items() if k != "type"}]),
    example(game_pitches=[{**PITCH, "at_bat": float("inf")}]),
    example(pa_prev={"type": "PO"}), example(pa_prev=3),
    example(balls=1.7), example(outs=True), example(game_pitches=[{**PITCH, "balls": -1}]),
    example(game_pitches=[{**PITCH, "strikes": 3}]), example(game_pitches=[{**PITCH, "balls": 0.5}]),
    example(pitcher_pitches_other_games_today=-1), example(batter_pitches_other_games_today=1.5),
], ids=lambda b: b.decode() if isinstance(b, bytes) else str({k: v for k, v in b.items() if api.EXAMPLE.get(k) != v})[:60])
def test_bad_input_is_400(url, body):
    code, a = call(url, body)
    assert code == 400 and a["error"], (code, a)


def test_whole_numbers_written_another_way_still_pass(url):
    assert call(url, example(balls=1.0, outs="1")) == call(url, example())


def test_too_large_is_413(url):
    assert call(url, b" " * (api.MAX_BODY + 1))[0] == 413
