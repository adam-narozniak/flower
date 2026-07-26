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
"""Tests for Flower Datasets logging integration."""

import logging
import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from unittest.mock import Mock

import pytest

from flwr_datasets.common import telemetry


@pytest.fixture(autouse=True)
def restore_telemetry_logger() -> Iterator[None]:
    """Restore process-global logger configuration after every test."""
    logger = logging.getLogger(telemetry.__name__)
    original_handlers = list(logger.handlers)
    original_level = logger.level
    original_propagate = logger.propagate

    yield

    for handler in list(logger.handlers):
        if handler in original_handlers:
            continue
        logger.removeHandler(handler)
        handler.close()
    logger.setLevel(original_level)
    logger.propagate = original_propagate


def test_package_logger_has_library_safe_defaults() -> None:
    """Leave output policy to applications and install only a no-op handler."""
    logger = logging.getLogger("flwr_datasets")

    assert logger.level == logging.NOTSET
    assert logger.propagate
    assert len(logger.handlers) == 1
    assert isinstance(logger.handlers[0], logging.NullHandler)


def test_package_import_preserves_user_logging_configuration() -> None:
    """Keep application-owned handlers, levels, and root configuration unchanged."""
    script = "\n".join(
        [
            "import importlib",
            "import logging",
            "package_logger = logging.getLogger('flwr_datasets')",
            "user_handler = logging.StreamHandler()",
            "user_handler.setLevel(logging.ERROR)",
            "package_logger.addHandler(user_handler)",
            "package_logger.setLevel(logging.ERROR)",
            "root = logging.getLogger()",
            "root_handlers = list(root.handlers)",
            "root_level = root.level",
            "import flwr_datasets",
            "importlib.reload(flwr_datasets)",
            "assert package_logger.level == logging.ERROR",
            "assert package_logger.handlers.count(user_handler) == 1",
            "assert user_handler.level == logging.ERROR",
            "assert sum(isinstance(h, logging.NullHandler) for h in package_logger.handlers) == 1",
            "assert root.handlers == root_handlers",
            "assert root.level == root_level",
        ]
    )

    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )


def test_telemetry_uses_package_logger_hierarchy() -> None:
    """Expose telemetry records through its conventional module logger."""
    assert telemetry.LOGGER.name == telemetry.__name__
    assert telemetry.LOGGER.level == logging.NOTSET
    assert telemetry.LOGGER.propagate


def test_telemetry_record_reaches_application_handlers(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Let an application capture opted-in telemetry through the package hierarchy."""
    monkeypatch.setattr(
        telemetry,
        "state",
        {
            "executor": None,
            "source": "source-id",
            "cluster": "cluster-id",
        },
    )
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "0")
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_LOGGING", "1")

    with caplog.at_level(logging.DEBUG, logger="flwr_datasets"):
        telemetry.create_event(telemetry.EventType.PING, None)

    records = [record for record in caplog.records if record.name == telemetry.__name__]
    assert len(records) == 1
    assert records[0].levelno == logging.DEBUG
    assert "POST" in records[0].getMessage()
    assert '"event_type": "PING"' in records[0].getMessage()


def test_telemetry_emits_no_record_when_inspection_is_disabled(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid telemetry log records unless inspection is explicitly requested."""
    monkeypatch.setattr(
        telemetry,
        "state",
        {
            "executor": None,
            "source": "source-id",
            "cluster": "cluster-id",
        },
    )
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "0")
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_LOGGING", "0")

    with caplog.at_level(logging.DEBUG, logger="flwr_datasets"):
        telemetry.create_event(telemetry.EventType.PING, None)

    assert not [
        record for record in caplog.records if record.name == telemetry.__name__
    ]


def test_telemetry_request_failure_is_debug_record(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report an optional-service failure without attaching a traceback."""
    error = urllib.error.URLError("unavailable")
    monkeypatch.setattr(
        telemetry,
        "state",
        {
            "executor": None,
            "source": "source-id",
            "cluster": "cluster-id",
        },
    )
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        Mock(side_effect=error),
    )
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_ENABLED", "1")
    monkeypatch.setattr(telemetry, "FLWR_TELEMETRY_LOGGING", "1")

    with caplog.at_level(logging.DEBUG, logger="flwr_datasets"):
        telemetry.create_event(telemetry.EventType.PING, None)

    failure_records = [
        record
        for record in caplog.records
        if record.name == telemetry.__name__
        and "Telemetry request failed" in record.getMessage()
    ]
    assert len(failure_records) == 1
    assert "unavailable" in failure_records[0].getMessage()
    assert failure_records[0].exc_info is None


def test_telemetry_console_inspection_is_reload_safe() -> None:
    """Keep the documented stderr inspection output singular after a reload."""
    script = "\n".join(
        [
            "import importlib",
            "from flwr_datasets.common import telemetry",
            "telemetry.state['source'] = 'source-id'",
            "telemetry.state['cluster'] = 'cluster-id'",
            "telemetry.create_event(telemetry.EventType.PING, None)",
            "telemetry = importlib.reload(telemetry)",
            "telemetry.state['source'] = 'source-id'",
            "telemetry.state['cluster'] = 'cluster-id'",
            "telemetry.create_event(telemetry.EventType.PING, None)",
        ]
    )
    env = os.environ.copy()
    env.update(
        {
            "FLWR_TELEMETRY_ENABLED": "0",
            "FLWR_TELEMETRY_LOGGING": "1",
        }
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )

    inspection_lines = [
        line for line in result.stderr.splitlines() if " - POST - " in line
    ]
    assert len(inspection_lines) == 2
    assert all('"event_type": "PING"' in line for line in inspection_lines)
