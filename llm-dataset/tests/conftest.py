import pytest

from sellerds.model import Call, Conversation, Turn


@pytest.fixture
def backpack():
    """A small annotated conversation shaped like 011_Backpack."""
    return Conversation("011_Backpack", "Backpack", [
        Turn("১৪ inch laptop. ২৫০০ টাকার মধ্যে হলে ভালো হয়।",
             "এই budget-এ CityPack ১৪ আছে ২২০০ টাকা, আর UrbanGo ১৫ আছে ২৪৫০ টাকা।",
             [Call("search_products", {"query": "laptop backpack", "max_price": 2500},
                   {"products": [{"product_id": "P-CITY14", "name": "CityPack 14", "price": 2200},
                                 {"product_id": "P-URBAN15", "name": "UrbanGo 15", "price": 2450}]})]),
        Turn("সাথে rain cover পাওয়া যাবে?", "চাইলে ২৫০ টাকায় আলাদা rain cover add করতে পারি।",
             [Call("search_products", {"query": "rain cover"},
                   {"products": [{"product_id": "P-RAIN", "name": "Rain Cover", "price": 250}]})]),
        Turn("ঠিক আছে, black CityPack আর একটা rain cover দেন।", "ঠিক আছে। CityPack ২২০০ টাকা আর rain cover ২৫০ টাকা—মোট ২৪৫০ টাকা।", []),
        Turn("Delivery charge কত? আমি Mirpur-এ থাকি।", "Mirpur-এ delivery charge ৮০ টাকা। সাধারণত ১–২ working day লাগে।",
             [Call("get_delivery_quote", {"area": "Mirpur"},
                   {"area": "Mirpur", "charge": 80, "days": "1-2 working days", "cod_available": True})]),
        Turn("ঠিক আছে, order করে দেন।", "আপনার order confirm হয়ে গেছে। Total ২৫৩০ টাকা, delivery সহ। Order number: ১২৪১।",
             [Call("create_order", {"items": [{"product_id": "P-CITY14", "variant": "black", "qty": 1},
                                              {"product_id": "P-RAIN", "qty": 1}],
                                    "area": "Mirpur", "payment_method": "cod"},
                   {"order_id": "1241", "item_total": 2450, "delivery_charge": 80, "grand_total": 2530})]),
    ])
