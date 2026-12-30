import re
from types import SimpleNamespace

import pytest

from reapp.agent.tools.errors import ToolFailure
from reapp.agent.tools.search_apartments import search_apartments
from reapp.agent.userdata import Channel, SessionUserdata
from reapp.db.session import SessionLocal
from reapp.repositories import property_repo


def _ctx() -> SimpleNamespace:
    return SimpleNamespace(userdata=SessionUserdata(channel=Channel.inbound_chat))


def _search(ctx=None, **criteria) -> str:
    return search_apartments((ctx or _ctx()).userdata, **criteria)


@pytest.mark.parametrize("location", ["Mirpur 10", "Baridhara DOHS"])
def test_sub_area_matches_address(location):
    db = SessionLocal()
    try:
        assert property_repo.search(db, location=location)
    finally:
        db.close()


def test_generator_synonym_matches_generator_backup():
    result = _search(listing_type="rent", amenities=["generator"])
    assert "No listings record" not in result
    assert "generator_backup" in result


def test_unknown_amenity_flagged():
    result = _search(location="Mohammadpur", listing_type="rent", amenities=["pet_friendly"])
    assert result.startswith("No listings record 'pet_friendly'")
    # A missing listing detail gets a viewing, not the head-office number.
    assert "head office" not in result
    assert "viewing" in result
    assert "Tell the customer you can't confirm" not in result


def test_amenity_nothing_has_is_dropped_before_area_or_budget():
    result = _search(location="Keraniganj", listing_type="either", amenities=["gym"])
    assert result.startswith("Nothing matched with 'gym', so the search dropped it.")
    assert "Found " in result


def test_only_the_amenity_nothing_has_is_dropped():
    # Keraniganj has lift homes but no gym: gym goes, lift stays.
    result = _search(location="Keraniganj", listing_type="either", amenities=["gym", "lift"])
    assert result.startswith("Nothing matched with 'gym', so")
    assert "'lift'" not in result.split("Found ")[0]
    listings = [line for line in result.splitlines() if line.startswith("#")]
    assert listings and all("lift" in line for line in listings)


def test_amenity_that_matches_is_kept():
    result = _search(listing_type="either", amenities=["gym"])
    assert "Nothing matched with" not in result
    assert "gym" in result


def test_listing_number_stable_across_searches():
    ctx = _ctx()
    _search(ctx, location="Uttara", listing_type="rent")
    first = dict(ctx.userdata.shown_listings)
    _search(ctx, location="Gulshan", listing_type="rent")
    result = _search(ctx, location="Uttara", listing_type="rent")
    for number, card in first.items():
        assert ctx.userdata.shown_listings[number]["id"] == card["id"]
        assert f"#{number} {card['title']}" in result


# --- sectors and their neighbours -------------------------------------------------


def _addresses(location, **criteria):
    db = SessionLocal()
    try:
        return [p.address_line for p in property_repo.search(db, location=location, limit=100, **criteria)]
    finally:
        db.close()


def test_mirpur_1_is_not_mirpur_10_to_14():
    addresses = _addresses("Mirpur 1")
    assert addresses
    for address in addresses:
        assert not re.search(r"(Mirpur|Section) 1\d", address), address


def test_uttara_sector_4_excludes_purbachal_sector_4():
    addresses = _addresses("Uttara Sector 4")
    assert addresses
    assert all("Purbachal" not in a for a in addresses)


def test_whole_area_includes_its_named_pockets():
    assert any("Lalmatia" in a for a in _addresses("Mohammadpur"))


def test_sector_with_matches_shows_only_that_sector():
    # "Tell me about the Mirpur 11 flat": the cards hold Mirpur 11 alone, no
    # neighbours padding the list.
    ctx = _ctx()
    result = _search(ctx, location="Mirpur 11", listing_type="sale")
    assert "(nearby" not in result
    assert "itself" not in result
    lines = [line for line in result.splitlines() if line.startswith("#")]
    assert lines and all("area: Mirpur 11" in line for line in lines)


def test_empty_sector_falls_back_to_neighbours():
    ctx = _ctx()
    result = _search(ctx, location="Mirpur 10", listing_type="rent", budget_max=15000)
    lines = [line for line in result.splitlines() if line.startswith("#")]
    assert lines and "(nearby" in lines[0]
    # Besides the neighbours, at most the one Mirpur 10 home just past the budget.
    own = [line for line in lines if "(nearby" not in line]
    assert len(own) <= 1 and all("area: Mirpur 10" in line for line in own)
    ids = [card["id"] for card in ctx.userdata.shown_listings.values()]
    assert len(ids) == len(set(ids))


def test_in_budget_neighbours_beat_the_out_of_budget_fallback():
    # Nothing in Mirpur 10 rents under 17,000, but Kazipara next door does.
    result = _search(location="Mirpur 10", listing_type="rent", budget_max=17000)
    assert "Kazipara (nearby, not Mirpur 10)" in result
    assert "Nothing in Mirpur 10 matched" not in result


def test_impossible_budget_gives_the_sector_price_range():
    result = _search(location="Mirpur 12", listing_type="rent", budget_max=100)
    assert "Nothing in Mirpur 12 matched" in result
    assert "(nearby" not in result


def test_bengali_digits_in_location_are_accepted():
    result = _search(location="Mirpur ১২", listing_type="sale")
    assert "English spelling" not in result
    assert "Mirpur 12" in result


def test_header_also_splits_sector_and_nearby():
    result = _search(location="Mirpur 10", listing_type="rent", budget_max=15000)
    assert "in Mirpur 10 itself" in result
    assert "shown on the customer's screen" in result


# --- budget band, house/flat, rent/sale and several areas ---------------------------


def _prices(result: str) -> list[int]:
    lines = [line for line in result.splitlines() if line.startswith("#")]
    return [int(re.search(r"— ([\d,]+) taka", line).group(1).replace(",", "")) for line in lines]


def test_budget_ranks_around_it_with_one_home_just_past():
    prices = _prices(_search(listing_type="rent", property_type="apartment", budget_max=15000))
    assert len(prices) == 5
    over = [p for p in prices if p > 15000]
    assert len(over) == 1 and over[0] <= 16500
    # Closest to 15,000 first, not the 7,000 flats.
    assert min(prices) > 7000


def test_strict_maximum_is_never_crossed():
    result = _search(
        listing_type="rent", property_type="apartment", budget_max=15000, budget_max_strict=True
    )
    prices = _prices(result)
    assert prices and all(p <= 15000 for p in prices)


def test_strict_minimum_is_never_crossed():
    prices = _prices(
        _search(listing_type="rent", budget_min=10000, budget_min_strict=True, budget_max=15000)
    )
    assert prices and all(p >= 10000 for p in prices)
    assert sum(p > 15000 for p in prices) <= 1


def test_more_shows_new_homes_inside_the_band():
    ctx = _ctx()
    _search(ctx, listing_type="rent", property_type="apartment", budget_max=15000)
    first = {card["id"] for card in ctx.userdata.shown_listings.values()}
    result = _search(ctx, listing_type="rent", property_type="apartment", budget_max=15000, more=True)
    prices = _prices(result)
    assert prices and all(p <= 16500 for p in prices)
    later = {card["id"] for card in ctx.userdata.shown_listings.values()} - first
    assert len(later) == len(prices)


def test_amenity_is_kept_when_bedrooms_empty_the_search():
    # No 2-bed rents under 15,000, but every flat has a lift: the lift isn't the cause.
    result = _search(listing_type="rent", bedrooms=2, amenities=["lift"], budget_max=15000)
    assert "Nothing matched with 'lift'" not in result
    assert "16,500 taka" in result


def test_house_means_any_flat():
    # There are no separate houses: "house" / বাড়ি searches every home.
    ctx = _ctx()
    result = _search(ctx, listing_type="rent", property_type="house", budget_max=20000)
    assert "No matching listings found" not in result
    assert ctx.userdata.shown_listings
    assert all(c["property_type"] == "apartment" for c in ctx.userdata.shown_listings.values())


def test_villa_means_duplex():
    ctx = _ctx()
    _search(ctx, property_type="villa", listing_type="either")
    assert ctx.userdata.shown_listings
    assert all(c["property_type"] == "duplex" for c in ctx.userdata.shown_listings.values())


def test_lakh_budget_without_type_searches_sale():
    ctx = _ctx()
    _search(ctx, budget_max=1500000)
    assert ctx.userdata.last_search["listing_type"] == "sale"
    assert all(c["listing_type"] == "sale" for c in ctx.userdata.shown_listings.values())


def test_thousands_budget_without_type_searches_rent():
    ctx = _ctx()
    _search(ctx, budget_max=15000)
    assert ctx.userdata.last_search["listing_type"] == "rent"


def test_sale_at_a_rent_budget_mentions_the_rentals():
    result = _search(listing_type="sale", budget_max=15000)
    assert "homes for rent fit this budget" in result


def test_kept_area_mentions_homes_elsewhere():
    result = _search(location="Gulshan", listing_type="rent", budget_max=15000)
    assert "Elsewhere," in result


def test_kept_bedrooms_mentions_fewer_bedrooms():
    result = _search(listing_type="rent", bedrooms=3, budget_max=15000)
    assert "With fewer bedrooms," in result


def test_either_area_shows_the_one_that_fits():
    ctx = _ctx()
    result = _search(
        ctx, locations=["Dhanmondi", "Mirpur"], location_mode="any", listing_type="rent",
        budget_max=15000,
    )
    assert "No matching listings found" not in result
    assert "Nothing in Dhanmondi matched" in result
    lines = [line for line in result.splitlines() if line.startswith("#")]
    assert lines and all("area: Mirpur" in line for line in lines)


def test_old_comma_location_is_either_area():
    result = _search(location="Dhanmondi, Mirpur", listing_type="rent", budget_max=15000)
    assert "No matching listings found" not in result
    assert "area: Mirpur" in result


def test_both_areas_split_the_slots_evenly():
    result = _search(
        locations=["Mirpur", "Uttara"], location_mode="all", listing_type="rent",
        budget_max=20000,
    )
    lines = [line for line in result.splitlines() if line.startswith("#")]
    in_mirpur = sum("area: Mirpur" in line for line in lines)
    in_uttara = sum("area: Uttara" in line for line in lines)
    assert len(lines) == 5 and {in_mirpur, in_uttara} <= {1, 2, 3} and abs(in_mirpur - in_uttara) <= 2


def test_three_areas_share_the_slots():
    result = _search(
        locations=["Mirpur", "Uttara", "Mohammadpur"], location_mode="all", listing_type="rent",
        budget_max=20000,
    )
    lines = [line for line in result.splitlines() if line.startswith("#")]
    for area in ("Mirpur", "Uttara", "Mohammadpur"):
        assert any(f"area: {area}" in line for line in lines), area


def test_area_with_its_city_still_narrows():
    ctx = _ctx()
    _search(ctx, location="Uttara, Dhaka", listing_type="rent")
    assert ctx.userdata.last_search["location"] == "Uttara, Dhaka"
    assert all("Uttara" in (c["neighborhood"] or "") for c in ctx.userdata.shown_listings.values())


# --- what the customer is told: the real total, rent or buy, size and bedrooms ---------


def test_the_total_is_told_not_the_five_shown():
    ctx = _ctx()
    result = _search(ctx, location="Uttara", listing_type="rent")
    total = int(re.search(r"Found (\d+) matching listings and picked 5 to show; (\d+) others", result).group(1))
    assert total == len(_addresses("Uttara", listing_type="rent")) > 5
    more = _search(ctx, location="Uttara", listing_type="rent", more=True)
    assert f"Found {total - 5} more matching listings" in more


def test_a_short_list_is_reported_as_it_is():
    result = _search(location="Mirpur 11", listing_type="sale")
    lines = [line for line in result.splitlines() if line.startswith("#")]
    assert len(lines) < 5 and f"Found {len(lines)} matching listings." in result


def test_rent_or_buy_is_asked_before_anything_is_shown():
    ctx = _ctx()
    sent = []
    ctx.userdata.emit = sent.append
    result = _search(ctx, location="Uttara")
    assert "নাকি ভাড়ার জন্য?" in result and "taka" not in result
    assert not sent and not ctx.userdata.shown_listings
    # Once said, it holds for the next area too.
    _search(ctx, location="Uttara", listing_type="sale")
    _search(ctx, location="Gulshan")
    assert ctx.userdata.last_search["listing_type"] == "sale"
    assert {c["listing_type"] for c in ctx.userdata.shown_listings.values()} == {"sale"}


def test_either_shows_rent_and_sale_without_asking():
    assert _search(location="Uttara", listing_type="either").startswith("Found")


def test_a_search_without_criteria_is_refused_or_continues_the_last_one():
    ctx = _ctx()
    with pytest.raises(ToolFailure, match="কোন এলাকায়"):
        _search(ctx)
    _search(ctx, location="Uttara", listing_type="rent")
    shown = dict(ctx.userdata.shown_listings)
    with pytest.raises(ToolFailure, match="Uttara"):
        _search(ctx)
    assert ctx.userdata.shown_listings == shown
    _search(ctx, more=True)
    assert len(ctx.userdata.shown_listings) == 10
    assert ctx.userdata.last_search == {"location": "Uttara", "listing_type": "rent"}


def _bedrooms(result: str) -> set[int]:
    return {int(n) for n in re.findall(r"(\d+)bd/", result)}


def _sizes(result: str) -> list[int]:
    return [int(n) for n in re.findall(r"(\d+) sqft, amenities", result)]


def test_two_bedrooms_means_two():
    assert _bedrooms(_search(location="Uttara", listing_type="rent", bedrooms=2)) == {2}
    roomier = _search(location="Uttara", listing_type="either", bedrooms=2, bedrooms_or_more=True, more=True)
    assert min(_bedrooms(roomier)) >= 2


def test_more_bedrooms_are_offered_only_when_nobody_has_the_number_asked_for():
    result = _search(location="Gulshan", listing_type="sale", bedrooms=1)
    assert result.startswith("No home with exactly 1 bedrooms matched in Gulshan")
    assert min(_bedrooms(result)) > 1


def test_size_is_a_filter():
    sizes = _sizes(_search(location="Uttara", listing_type="rent", sqft=1200))
    assert sizes and all(1140 <= s <= 1260 for s in sizes)
    sizes = _sizes(_search(location="Uttara", listing_type="sale", sqft=1200, sqft_mode="at_least"))
    assert sizes and min(sizes) >= 1200


def test_no_home_of_that_size_shows_the_closest_and_says_so():
    result = _search(location="Uttara", listing_type="rent", bedrooms=2, budget_max=18000, sqft=1200)
    assert result.startswith("No home of about 1,200 sqft matched in Uttara within the budget; that size starts at")
    assert _sizes(result) and all(s < 1140 for s in _sizes(result))


def test_a_purchase_budget_is_not_carried_into_a_rental_search():
    ctx = _ctx()
    budget = {"budget_min": 8_000_000, "budget_max": 12_000_000}
    _search(ctx, location="Dhanmondi", listing_type="sale", **budget)
    result = _search(ctx, location="Dhanmondi", listing_type="rent", **budget)
    assert result.startswith("Found")
    assert ctx.userdata.last_search == {"location": "Dhanmondi", "listing_type": "rent"}
