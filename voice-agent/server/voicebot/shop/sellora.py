"""Test setup for the Sellora chat LLM (Gemma 4 E4B LoRA on sellora-ecommerce@v1, run r-3fce2683): its training
prompt and a RAG template that keeps store facts to the uploaded knowledge base (that model has no tools)."""

# One of the four system prompts in sellora-ecommerce@v1, word for word.
SELLORA_SYSTEM_PROMPT = ("তুমি বাংলাদেশের একটি অনলাইন স্টোরের কাস্টমার সাপোর্ট প্রতিনিধি। স্বাভাবিক, প্রাঞ্জল ও পেশাদার "
                         "বাংলাদেশি বাংলায় কথা বলবে। অজানা তথ্য বানিয়ে বলবে না।")

# Not trained: added to the system prompt when the RAG finds notes (e.g. mock_rag.txt, the mock shop's knowledge base).
SELLORA_RAG_TEMPLATE = """দোকানের তথ্য (গ্রাহকের প্রশ্নের সঙ্গে মিল পাওয়া অংশ):

{context}

দোকানের নাম, পণ্য, দাম, স্টক, ডেলিভারি, পেমেন্ট, অফার আর রিটার্নের তথ্য শুধু এখান থেকে বলবে। এখানে না থাকলে অনুমান না করে জানাও যে তথ্যটি নিশ্চিত নয়, আর সাপোর্ট টিমের সাথে যোগাযোগ করতে বলো।"""
