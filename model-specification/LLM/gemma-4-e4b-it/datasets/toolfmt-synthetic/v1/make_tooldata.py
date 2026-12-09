
import json, random, sys
sys.stdout.reconfigure(encoding="utf-8")
random.seed(7)
BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
bn = lambda n: str(n).translate(BN)
TOOLS = [
 {"type":"function","function":{"name":"search_products","description":"Search the shop catalog by text and optional budget.",
  "parameters":{"type":"object","properties":{"query":{"type":"string"},"max_price":{"type":"integer"}},"required":["query"]}}},
 {"type":"function","function":{"name":"get_delivery_quote","description":"Delivery charge and days for an area.",
  "parameters":{"type":"object","properties":{"area":{"type":"string"}},"required":["area"]}}},
 {"type":"function","function":{"name":"get_shop_policy","description":"Shop policy text for a topic.",
  "parameters":{"type":"object","properties":{"topic":{"type":"string","enum":["payment","return","warranty"]}},"required":["topic"]}}},
 {"type":"function","function":{"name":"create_order","description":"Place an order and return its number and total.",
  "parameters":{"type":"object","properties":{"product_id":{"type":"string"},"quantity":{"type":"integer"},"customer_name":{"type":"string"},
   "phone":{"type":"string"},"area":{"type":"string"},"payment_method":{"type":"string","enum":["cod","bkash"]}},
   "required":["product_id","quantity","customer_name","phone","area","payment_method"]}}},
]
SYSTEM = "তুমি একটি অনলাইন শপের বিক্রেতা। দাম, স্টক, ডেলিভারি আর নিয়ম শুধু tool থেকে নিয়ে বলবে, নিজে থেকে বানাবে না।"
P = [("backpack","laptop backpack","CityPack 14"),("pressure cooker","৫ liter pressure cooker","SteelPro 5L"),("bedsheet","double bedsheet","CottonNest Double"),
     ("power bank","২০০০০mAh power bank","VoltMax 20K"),("table lamp","LED table lamp","GlowDesk"),("gas stove","double gas stove","FlameKing Double"),
     ("smart watch","smart watch","FitPulse S2"),("rice cooker","rice cooker","RiceMate 1.8L"),("earbuds","wireless earbuds","SoundBuds Pro"),
     ("blender","blender","BlendMax 600")]
AREAS = ["Mirpur","Uttara","Dhanmondi","Bashundhara R/A","Mohammadpur","Gazipur"]
NAMES = [("রাহাত","01711223344"),("নুসরাত","01819876543"),("তানভীর","01611112222"),("সুমাইয়া","01922334455")]
def tc(name, args, i): return {"role":"assistant","content":None,"tool_calls":[{"id":f"c{i}","type":"function","function":{"name":name,"arguments":args}}]}
def tr(name, obj, i): return {"role":"tool","tool_call_id":f"c{i}","name":name,"content":json.dumps(obj, ensure_ascii=False)}
rows = []
for k in range(20):
    noun, q, model = P[k % len(P)]
    price = random.choice(range(900, 6000, 50)); budget = price + random.choice([200, 500, 1000])
    area = random.choice(AREAS); fee = random.choice([60, 80, 90, 100, 120]); days = random.choice(["১–২","২–৩"])
    name, phone = random.choice(NAMES); pid = f"P{1000+k}"; order_no = random.randint(2000, 9999)
    oos = k % 5 == 4
    m = [{"role":"system","content":SYSTEM},
         {"role":"user","content":f"একটা {noun} খুঁজছি, {bn(budget)} টাকার মধ্যে হলে ভালো হয়।"},
         tc("search_products", {"query": q, "max_price": budget}, 1)]
    if oos:
        m += [tr("search_products", [], 1),
              {"role":"assistant","content":f"দুঃখিত, এই budget-এ এখন কোনো {noun} stock-এ নাই। Budget একটু বাড়াতে পারলে আমি আবার দেখে দিতে পারি।"},
              {"role":"user","content":"আচ্ছা, পরে জানাব। ধন্যবাদ।"},
              {"role":"assistant","content":"আপনাকেও ধন্যবাদ। দরকার হলে যেকোনো সময় নক দিবেন।"}]
    else:
        m += [tr("search_products", [{"product_id": pid, "name": model, "price": price, "in_stock": True}], 1),
              {"role":"assistant","content":f"জি, {model} আছে, দাম {bn(price)} টাকা। আপনার budget-এর মধ্যেই পড়বে।"},
              {"role":"user","content":"দেখতে কেমন? ভালো হবে তো?"},
              {"role":"assistant","content":"অনেকেই নিচ্ছে, review-ও ভালো। চাইলে ছবি পাঠাতে পারি।"},
              {"role":"user","content":f"আমি {area}-এ থাকি, delivery charge কত?"},
              tc("get_delivery_quote", {"area": area}, 2),
              tr("get_delivery_quote", {"area": area, "charge": fee, "days": days, "cod_available": True}, 2),
              {"role":"assistant","content":f"{area}-এ delivery charge {bn(fee)} টাকা, সাধারণত {days} দিন লাগে।"},
              {"role":"user","content":"Cash on delivery হবে তো?"},
              tc("get_shop_policy", {"topic": "payment"}, 3),
              tr("get_shop_policy", {"topic": "payment", "text": "Cash on delivery আর bKash দুইটাই চলে। COD-তে product হাতে পেয়ে টাকা দিবেন।"}, 3),
              {"role":"assistant","content":"জি, Cash on Delivery হবে। Product হাতে পেয়ে তারপর payment করবেন।"},
              {"role":"user","content":"ঠিক আছে, একটা order করে দেন।"},
              {"role":"assistant","content":"অবশ্যই। আপনার নাম আর phone number টা দিন।"},
              {"role":"user","content":f"{name}, {phone}"},
              tc("create_order", {"product_id": pid, "quantity": 1, "customer_name": name, "phone": phone, "area": area, "payment_method": "cod"}, 4),
              tr("create_order", {"order_id": str(order_no), "item_total": price, "delivery_charge": fee, "grand_total": price + fee}, 4),
              {"role":"assistant","content":f"আপনার order confirm হয়ে গেছে। Total {bn(price+fee)} টাকা, delivery সহ। Order number: {bn(order_no)}।"}]
    rows.append({"messages": m, "tools": TOOLS})
out = sys.argv[1]
with open(out, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows ->", out)
