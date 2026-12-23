"""The English words the agent may have to say: from the listings, the offers and the agency's details.

Handed to the voice's word table (voicebot.bn.latin) when the service starts and when one of them is saved in the
dashboard, so a new name has its Bangla spelling before a customer asks about it. Customers' names are not included."""

import logging

from sqlalchemy import select

from reapp.db.session import SessionLocal
from reapp.models.offer import Offer
from reapp.models.property import Property
from reapp.services import agent_config_service

log = logging.getLogger(__name__)


def texts() -> list[str]:
    config = agent_config_service.load()
    out = [config.agency_name, config.agency_address, config.assistant_name]
    db = SessionLocal()
    try:
        for p in db.scalars(select(Property).where(Property.is_active)):
            out += [p.title, p.address_line, p.city, p.neighborhood, *(p.amenities or [])]
        out += db.scalars(select(Offer.title).where(Offer.is_active))
    finally:
        db.close()
    return [t for t in out if t]


def learn(translit) -> None:
    if translit is None:   # TRANSLIT=false
        return
    new = translit.warm(texts())
    if new:
        log.info("%d new English words in the listings, offers and agency details are being spelled", new)
