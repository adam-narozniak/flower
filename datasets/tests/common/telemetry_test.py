# Copyright 2026 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for telemetry boundaries and source identifiers."""

import datetime
import json
import os
import platform
import urllib.error
import urllib.request
import uuid
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest

from flwr_datasets.common import telemetry
from flwr_datasets.common.telemetry import _get_source_id
from flwr_datasets.common.version import package_name, package_version


@pytest.fixture(autouse=True)
def isolate_telemetry_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every test independent state without creating a real executor."""
    monkeypatch.setattr(
        telemetry,
        "state",
        {
            "executor": None,
            "source": "source-id",
            "cluster": "cluster-id",
        },
    )


def test_event_reuses_single_worker_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Queue telemetry work and return futures without timing assumptions."""
    first_future: Future[str] = Future()
    second_future: Future[str] = Future()
    executor = Mock()
    executor.submit.side_effect = [first_future, second_future]
    executor_factory = Mock(return_value=executor)
    monkeypatch.setattr(telemetry, "ThreadPoolExecutor", executor_factory)
    details = {"partition_id": 3}

    first_result = telemetry.event(
        telemetry.EventType.LOAD_PARTITION_CALLED,
        details,
    )
    second_result = telemetry.event(telemetry.EventType.PING)

    assert first_result is first_future
    assert second_result is second_future
    executor_factory.assert_called_once_with(max_workers=1)
    assert executor.submit.call_args_list == [
        call(
            telemetry.create_event,
            telemetry.EventType.LOAD_PARTITION_CALLED,
            details,
        ),
        call(telemetry.create_event, telemetry.EventType.PING, None),
    ]


def _fix_telemetry_context(monkeypatch: pytest.MonkeyPatch) -> str:
    """Replace machine- and time-specific telemetry context values."""
    event_date = datetime.datetime(2026, 7, 26, 10, 0, tzinfo=datetime.UTC)
    datetime_class = Mock()
    datetime_class.now.return_value = event_date
    monkeypatch.setattr(datetime, "datetime", datetime_class)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(platform, "system", lambda: "TestOS")
    monkeypatch.setattr(platform, "release", lambda: "test-release")
    monkeypatch.setattr(platform, "platform", lambda: "test-platform")
    monkeypatch.setattr(platform, "python_implementation", lambda: "CPython")
    monkeypatch.setattr(platform, "python_version", lambda: "3.13.0")
    monkeypatch.setattr(platform, "machine", lambda: "test-machine")
    monkeypatch.setattr(platform, "architecture", lambda: ("64bit", "test-format"))
    monkeypatch.setattr(
        platform,
        "uname",
        lambda: SimpleNamespace(version="test-version"),
    )
    return event_date.isoformat()


def test_create_event_posts_json_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send the documented JSON request and return the decoded response."""
    event_date = _fix_telemetry_context(monkeypatch)
    response = MagicMock()
    response.read.return_value = b'{"status":"created"}'
    response_context = MagicMock()
    response_context.__enter__.return_value = response
    urlopen = Mock(return_value=response_context)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "1")
    details = {"partition_id": 3}

    result = telemetry.create_event(
        telemetry.EventType.LOAD_PARTITION_CALLED,
        details,
    )

    assert result == '{"status":"created"}'
    request = urlopen.call_args.args[0]
    urlopen.assert_called_once_with(request, timeout=60)
    assert request.full_url == telemetry.TELEMETRY_EVENTS_URL
    assert request.get_method() == "POST"
    assert request.get_header("Content-type") == "application/json"
    assert request.get_header("User-agent") == (f"{package_name}/{package_version}")

    payload = json.loads(request.data)
    assert payload == {
        "event_type": "LOAD_PARTITION_CALLED",
        "event_details": details,
        "context": {
            "source": "source-id",
            "cluster": "cluster-id",
            "date": event_date,
            "package": {
                "package_name": package_name,
                "package_version": package_version,
            },
            "hw": {"cpu_count": 8},
            "platform": {
                "system": "TestOS",
                "release": "test-release",
                "platform": "test-platform",
                "python_implementation": "CPython",
                "python_version": "3.13.0",
                "machine": "test-machine",
                "architecture": ["64bit", "test-format"],
                "version": "test-version",
            },
        },
    }


def test_create_event_does_not_open_url_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Honor telemetry opt-out without opening a network connection."""
    urlopen = Mock()
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "0")

    result = telemetry.create_event(telemetry.EventType.PING, None)

    assert result == "disabled"
    urlopen.assert_not_called()


def test_create_event_handles_url_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return the fallback result when the telemetry service is unavailable."""
    urlopen = Mock(side_effect=urllib.error.URLError("unavailable"))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "1")

    result = telemetry.create_event(telemetry.EventType.PING, None)

    assert result == "disabled"
    urlopen.assert_called_once()


def test_get_source_id_creates_identifier_under_configured_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create and persist a UUID without touching the real home directory."""
    expected = uuid.UUID("d6fc32bb-b1a1-4802-89ed-6a3b640d9582")
    monkeypatch.setattr(telemetry, "_get_home", lambda: tmp_path)
    monkeypatch.setattr(uuid, "uuid4", lambda: expected)

    source_id = _get_source_id()

    assert source_id == str(expected)
    assert (tmp_path / ".flwr" / "source").read_text(encoding="utf-8") == str(expected)


def test_get_source_id_reuses_persisted_identifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse an existing valid UUID instead of generating another one."""
    expected = "d6fc32bb-b1a1-4802-89ed-6a3b640d9582"
    source_directory = tmp_path / ".flwr"
    source_directory.mkdir()
    (source_directory / "source").write_text(expected, encoding="utf-8")
    monkeypatch.setattr(telemetry, "_get_home", lambda: tmp_path)

    def fail_uuid_generation() -> None:
        raise AssertionError("uuid4 should not be called")

    monkeypatch.setattr(uuid, "uuid4", fail_uuid_generation)

    assert _get_source_id() == expected


def test_get_source_id_reports_invalid_persisted_identifier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report an invalid source file without replacing its contents."""
    source_directory = tmp_path / ".flwr"
    source_directory.mkdir()
    source_file = source_directory / "source"
    source_file.write_text("not-a-uuid", encoding="utf-8")
    monkeypatch.setattr(telemetry, "_get_home", lambda: tmp_path)

    assert _get_source_id() == "invalid"
    assert source_file.read_text(encoding="utf-8") == "not-a-uuid"


def test_get_source_id_returns_unavailable_without_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return the fallback identifier when a home directory cannot be resolved."""

    def fail_home_resolution() -> Path:
        raise RuntimeError

    monkeypatch.setattr(telemetry, "_get_home", fail_home_resolution)

    assert _get_source_id() == "unavailable"


def test_get_source_id_returns_unavailable_when_directory_cannot_be_created(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return the fallback identifier when the Flower directory is not writable."""
    monkeypatch.setattr(telemetry, "_get_home", lambda: tmp_path)

    def deny_directory_creation(
        _path: Path,
        *args: object,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        raise PermissionError

    monkeypatch.setattr(Path, "mkdir", deny_directory_creation)

    assert _get_source_id() == "unavailable"


def test_get_source_id_returns_unavailable_when_file_cannot_be_created(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return the fallback identifier when the source file is not writable."""
    (tmp_path / ".flwr").mkdir()
    monkeypatch.setattr(telemetry, "_get_home", lambda: tmp_path)

    def deny_file_creation(
        _path: Path,
        *args: object,
        **kwargs: object,
    ) -> None:
        del args, kwargs
        raise PermissionError

    monkeypatch.setattr(Path, "touch", deny_file_creation)

    assert _get_source_id() == "unavailable"
