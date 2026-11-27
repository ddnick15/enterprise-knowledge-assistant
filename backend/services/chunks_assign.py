# from chunking import fixed_size_chunking, sentence_chunking #count_tokens

# text = open("data/processed/leave_policy_pdf.json").read()  # or load properly

# for name, fn in [("fixed", fixed_size_chunking), ("sentence", sentence_chunking)]:
#     chunks = fn(text, {"source": "leave_policy.pdf", "page_number": 1}, 500, 50)
#     lens = [c["token_count"] for c in chunks]
#     print(f"{name}: {len(chunks)} chunks, avg={sum(lens)/len(lens):.0f} tokens, "
#           f"min={min(lens)}, max={max(lens)}")