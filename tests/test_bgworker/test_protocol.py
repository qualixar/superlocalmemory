# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""The background worker's wire protocol: JSON lines, versioned, bounded (WP-4 spec section 2)."""

from __future__ import annotations

import json

import pytest

from superlocalmemory.core.bgworker import protocol as p


def _round_trip(message):
    line = p.encode(message)
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    return p.decode(line)


@pytest.mark.parametrize("message", [
    p.Hello(protocol=1, build="4.2.37", pid=123),
    p.HelloAck(),
    p.Job(id="j1", family="graph_metrics", key="graph_metrics:default:1", args={"damping": 0.85},
          deadline_s=900.0),
    p.Cancel(id="j1"),
    p.Drain(),
    p.Heartbeat(rss_mb=312.5, job="j1"),
    p.Heartbeat(rss_mb=40.0, job=None),
    p.Result(id="j1", ok=True, payload={"rows": [["a", 1.5]]}, cpu_s=1.23, wall_s=2.0),
    p.Result(id="j1", ok=False, error="boom"),
    p.Bye(),
])
def test_every_message_survives_a_round_trip(message) -> None:
    assert _round_trip(message) == message


def test_every_line_carries_the_protocol_version() -> None:
    raw = json.loads(p.encode(p.Drain()))
    assert raw == {"t": "drain", "v": p.PROTOCOL_VERSION}
    assert p.PROTOCOL_VERSION == 1


def test_a_different_version_is_a_protocol_violation() -> None:
    line = json.dumps({"t": "drain", "v": 2}).encode() + b"\n"
    with pytest.raises(p.ProtocolError) as err:
        p.decode(line)
    assert err.value.code == p.PROTOCOL_VIOLATION


def test_a_missing_version_is_a_protocol_violation() -> None:
    with pytest.raises(p.ProtocolError) as err:
        p.decode(b'{"t":"drain"}\n')
    assert err.value.code == p.PROTOCOL_VIOLATION


def test_an_unknown_type_is_a_protocol_violation() -> None:
    with pytest.raises(p.ProtocolError) as err:
        p.decode(b'{"t":"run_this_sql","v":1}\n')
    assert err.value.code == p.PROTOCOL_VIOLATION


@pytest.mark.parametrize("line", [b"not json\n", b"[1,2]\n", b"\n", b"", b'{"v":1}\n', b"\xff\xfe\n"])
def test_garbage_is_a_protocol_violation(line) -> None:
    with pytest.raises(p.ProtocolError) as err:
        p.decode(line)
    assert err.value.code == p.PROTOCOL_VIOLATION


def test_a_line_over_the_size_limit_is_refused_when_read() -> None:
    big = b'{"t":"hb","v":1,"rss_mb":1,"job":"' + b"x" * (p.MAX_LINE_BYTES + 1) + b'"}\n'
    with pytest.raises(p.ProtocolError) as err:
        p.decode(big)
    assert err.value.code == p.PROTOCOL_VIOLATION and "size" in str(err.value)


def test_a_message_over_the_size_limit_is_refused_when_written() -> None:
    with pytest.raises(p.ProtocolError):
        p.encode(p.Result(id="j", ok=True, payload={"blob": "x" * (p.MAX_LINE_BYTES + 10)}))


def test_a_field_of_the_wrong_type_is_a_protocol_violation() -> None:
    for bad in (b'{"t":"job","v":1,"id":7,"family":"f","key":"k","args":{},"deadline_s":5}\n',
                b'{"t":"job","v":1,"id":"j","family":"f","key":"k","args":[],"deadline_s":5}\n',
                b'{"t":"job","v":1,"id":"j","family":"f","key":"k","args":{},"deadline_s":-1}\n',
                b'{"t":"hello","v":1,"protocol":"1","build":"b","pid":1}\n',
                b'{"t":"hb","v":1,"rss_mb":"big","job":null}\n',
                b'{"t":"result","v":1,"id":"j","ok":"yes"}\n'):
        with pytest.raises(p.ProtocolError):
            p.decode(bad)


def test_a_newline_inside_a_payload_never_splits_the_line() -> None:
    line = p.encode(p.Result(id="j", ok=True, payload={"text": "a\nb\r\nc"}))
    assert line.count(b"\n") == 1
    assert p.decode(line).payload == {"text": "a\nb\r\nc"}


def test_a_large_row_payload_is_split_into_parts_and_reassembled_in_order() -> None:
    rows = [[f"fact-{i:06d}-" + "x" * 40, "default", i / 7.0, i % 9, 0.5, 0.25] for i in range(100_000)]
    payload = {"rows": rows, "facts": 100_000, "engine": "networkx", "notes": ["n"]}
    parts = list(p.split_result("j1", payload, rows_key="rows", cpu_s=3.0, wall_s=4.0))
    assert len(parts) > 1
    assert [m.part for m in parts] == list(range(1, len(parts) + 1))
    assert all(m.of == len(parts) for m in parts)
    for message in parts:
        assert len(p.encode(message)) <= p.MAX_LINE_BYTES
    assembler = p.PartAssembler()
    done = None
    for message in map(_round_trip, parts):
        done = assembler.add(message)
    assert done is not None and done.ok and done.part == done.of == 1
    assert done.payload["rows"] == rows
    assert done.payload["facts"] == 100_000 and done.cpu_s == 3.0 and done.wall_s == 4.0


def test_a_small_payload_is_one_part() -> None:
    parts = list(p.split_result("j", {"rows": [[1]], "facts": 1}, rows_key="rows"))
    assert len(parts) == 1 and parts[0].part == 1 and parts[0].of == 1


def test_parts_out_of_order_or_mixed_jobs_are_a_protocol_violation() -> None:
    assembler = p.PartAssembler()
    assembler.add(p.Result(id="a", ok=True, payload={"rows": [1]}, part=1, of=3))
    with pytest.raises(p.ProtocolError):
        assembler.add(p.Result(id="a", ok=True, payload={"rows": [2]}, part=3, of=3))
    assembler = p.PartAssembler()
    assembler.add(p.Result(id="a", ok=True, payload={"rows": [1]}, part=1, of=2))
    with pytest.raises(p.ProtocolError):
        assembler.add(p.Result(id="b", ok=True, payload={"rows": [2]}, part=2, of=2))


def test_a_failed_result_passes_through_the_assembler_at_once() -> None:
    done = p.PartAssembler().add(p.Result(id="a", ok=False, error="x"))
    assert done is not None and not done.ok and done.error == "x"


def test_read_line_returns_lines_then_none_at_end() -> None:
    import io

    stream = io.BytesIO(p.encode(p.Drain()) + p.encode(p.Bye()))
    assert p.decode(p.read_line(stream)) == p.Drain()
    assert p.decode(p.read_line(stream)) == p.Bye()
    assert p.read_line(stream) is None


def test_read_line_refuses_an_endless_line_without_reading_it_all() -> None:
    import io

    class _Endless(io.RawIOBase):
        read_total = 0

        def readable(self) -> bool:
            return True

        def readinto(self, buffer) -> int:
            buffer[:] = b"x" * len(buffer)
            _Endless.read_total += len(buffer)
            return len(buffer)

    stream = io.BufferedReader(_Endless(), buffer_size=65536)
    with pytest.raises(p.ProtocolError):
        p.read_line(stream)
    assert _Endless.read_total < p.MAX_LINE_BYTES + 3 * 65536
