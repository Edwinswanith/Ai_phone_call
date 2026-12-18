"""Record call failures without logging provider payloads or conversation data."""

import logging
import traceback

from app.voice.session import Conversation

logger = logging.getLogger(__name__)


def record_failure(
    call: Conversation, component: str, message: str, *,
    origin: str | None = None, exception: Exception | None = None,
) -> None:
    if call.error:
        return
    call.error = message
    call.error_component = component
    call.trace_personal("pipeline_error", component=component, stage=origin, error_type=type(exception).__name__
                        if exception else None, detail=message)
    logger.error("Call %s failed in %s [%s]. %s", call.id, component, origin or component, message)
    if exception is not None:
        stack = "\n".join(
            f"  {frame.filename}:{frame.lineno} in {frame.name}"
            for frame in traceback.extract_tb(exception.__traceback__)
        )
        logger.error("Call %s %s traceback\n%s", call.id, type(exception).__name__, stack)
