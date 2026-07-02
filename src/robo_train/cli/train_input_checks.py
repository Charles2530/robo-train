"""Train CLI wrapper around shared backend input checks."""

from __future__ import annotations

from typing import Any

from frameworks.backend_input_preflight import require_backend_payload_inputs


def require_train_payload_inputs(payload: dict[str, Any]) -> None:
    """Fail if train payload dataset or checkpoint inputs are missing."""
    require_backend_payload_inputs(payload)
