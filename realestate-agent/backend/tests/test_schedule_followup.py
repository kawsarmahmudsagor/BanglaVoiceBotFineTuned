import uuid
from types import SimpleNamespace

import pytest
from reapp.agent.tools.errors import ToolFailure

from reapp.agent.tools.schedule_followup import schedule_followup
from reapp.agent.userdata import Channel, SessionUserdata


def test_past_followup_rejected():
    ctx = SimpleNamespace(
        userdata=SessionUserdata(
            channel=Channel.outbound_coldcall,
            client=SimpleNamespace(id=uuid.uuid4()),
            call_schedule_id=uuid.uuid4(),
        )
    )
    with pytest.raises(ToolFailure):
        schedule_followup(ctx.userdata, follow_up_date="2020-01-01T10:00:00", note="busy")
