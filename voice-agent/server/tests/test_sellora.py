from voicebot.shop.sellora import SELLORA_RAG_TEMPLATE, SELLORA_SYSTEM_PROMPT

# One of the four system prompts of sellora-ecommerce@v1, word for word (the run r-3fce2683 was trained with them).
TRAINED = ("তুমি বাংলাদেশের একটি অনলাইন স্টোরের কাস্টমার সাপোর্ট প্রতিনিধি। স্বাভাবিক, প্রাঞ্জল ও পেশাদার "
           "বাংলাদেশি বাংলায় কথা বলবে। অজানা তথ্য বানিয়ে বলবে না।")


def test_sellora_prompt_is_the_trained_one():
    assert SELLORA_SYSTEM_PROMPT == TRAINED


def test_sellora_rag_template_has_the_context_slot_once():
    assert SELLORA_RAG_TEMPLATE.count("{context}") == 1
