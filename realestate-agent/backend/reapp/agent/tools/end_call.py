from reapp.agent.userdata import SessionUserdata


def end_call(userdata: SessionUserdata, reason: str | None = None) -> str:
    """Asks the browser to end the call, once the goodbye has been said. A second
    call does nothing."""
    if userdata.ending:
        return ""
    userdata.ending = True
    userdata.emit({"type": "end_call", "reason": reason or ""})
    return "কল শেষ করা হচ্ছে।"
