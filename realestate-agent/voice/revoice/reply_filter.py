"""The session's reply filter for a call (VoiceSession reply_filter_factory): hides the "[show:N]" listing markers.

The agent opens a reply about one shortlisted listing with "[show:N]" (reapp.agent.listing_focus). The marker is
stripped from the streamed reply before it is shown, spoken or stored, and listing N's card goes to the browser as a
listing_focus event as soon as the marker is seen. A reply without a marker that names exactly one shown listing
focuses that one when it ends. The text also passes revoice.reply_guard, which stops a false "it's booked" or price. Nothing is focused while the reply's tools put the shortlist or the booking form on
screen, or while the form is shown.
"""

import re

from reapp.agent.listing_focus import SCREEN_TOOLS, MarkerStripper, listings_named, may_focus, show_listing
from reapp.agent.tools.end_call import end_call
from reapp.agent.userdata import SessionUserdata
from revoice.reply_guard import ReplyGuard
from revoice.tools import RealEstateTools


GOODBYE = "ধন্যবাদ, ভালো থাকবেন!"
NOT_UNDERSTOOD = "দুঃখিত, বুঝতে পারিনি। আরেকবার বলবেন?"
_FAREWELL = re.compile(r"ভালো থাকবেন|ভাল থাকবেন|আল্লাহ হাফেজ|আল্লাহ হাফিজ|খোদা হাফেজ")
# The voice stumbles over dashes (the prompt forbids them, models still write them): a range keeps a hyphen, any other
# dash is a pause.
_DASHES = str.maketrans({"\N{NON-BREAKING HYPHEN}": "-", "\N{HYPHEN}": "-", "\N{EN DASH}": "-", "\N{EM DASH}": ",",
                         "*": None, "#": None, "`": None})
_DEVANAGARI = {chr(c): chr(c + 0x80) for c in range(0x0901, 0x0964)}   # the two blocks are laid out in parallel
_CLEAN = {**_DASHES, **{ord(k): v for k, v in _DEVANAGARI.items()}}


def spoken_text(text: str) -> str:
    """A reply chunk without the characters the Bangla voice cannot say."""
    return text.translate(_CLEAN)


class ListingFocusFilter:
    """One reply's filter (feed each chunk, then finish)."""

    def __init__(self, userdata: SessionUserdata, tools: RealEstateTools) -> None:
        self._userdata = userdata
        self._tools = tools
        self._first_call = tools.call_count   # this reply's tools are the ones called from now on
        self._stripper = MarkerStripper()
        self._guard = ReplyGuard(userdata, tools, tools.facts)
        self._spoken: list[str] = []
        self._sent = False

    def _may_focus(self) -> bool:
        used = any(name in SCREEN_TOOLS for name in self._tools.called_since(self._first_call))
        return may_focus(self._userdata, used)

    def _on_markers(self) -> None:
        if not self._sent and self._stripper.numbers and self._may_focus():
            self._sent = True
            show_listing(self._userdata, self._stripper.numbers[0])

    def feed(self, chunk: str) -> str:
        text = self._guard.feed(spoken_text(self._stripper.feed(chunk)))
        self._spoken.append(text)
        self._on_markers()
        return text

    def finish(self) -> str:
        ended = "end_call" in self._tools.called_since(self._first_call)
        rest = self._guard.feed(spoken_text(self._stripper.flush())) + self._guard.finish(ended)
        self._spoken.append(rest)
        self._on_markers()
        if not self._stripper.numbers and self._may_focus():
            named = listings_named("".join(self._spoken), self._userdata.shown_listings)
            if len(named) == 1:
                show_listing(self._userdata, named.pop())
        return rest + self._ending()

    def _ending(self) -> str:
        """Keeps a call from ending in silence or not at all: a goodbye for a bare end_call, a hang-up for a goodbye
        without one (models often forget the tool), and a line for a reply with no text."""
        reply = "".join(self._spoken).strip()
        ended = "end_call" in self._tools.called_since(self._first_call)
        if not reply:
            return GOODBYE if ended else NOT_UNDERSTOOD
        # Not after an action (a follow-up or a new viewing time just set): the caller may still correct it.
        acted = set(self._tools.called_since(self._first_call)) - {"confirm_interest"}
        if not ended and not acted and _FAREWELL.search(reply) and "?" not in reply and self._tools.offers("end_call"):
            end_call(self._userdata, "farewell")
        return ""
