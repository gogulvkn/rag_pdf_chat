import json
import os
import random
import re

import chromadb
from openai import OpenAI

MODEL = "openai/gpt-oss-20b"
N = 15

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)
col = chromadb.PersistentClient(path="./db").get_or_create_collection("docs_v2")

data = col.get(include=["documents"])
docs = [d for d in data["documents"] if len(d) > 300]
random.seed(42)
random.shuffle(docs)

PROMPT = """From the passage below, write ONE specific question that this passage answers,
and pick ONE short exact phrase (1-3 words) copied from the passage that is part of the answer.
Do not copy the question's wording from the passage. Reply ONLY as JSON:
{{"question": "...", "keyword": "..."}}

Passage:
{p}"""

out = []
for d in docs:
    if len(out) >= N:
        break
    try:
        r = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": PROMPT.format(p=d)}],
            temperature=0.3,
            max_tokens=500,
        )
        txt = r.choices[0].message.content
        item = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
        if item["keyword"].lower() in d.lower():  # keyword must really be in the chunk
            out.append(item)
            print(len(out), item["question"], "->", item["keyword"])
    except Exception as e:
        print("skip:", e)

json.dump(out, open("eval_set.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"\nSaved {len(out)} questions to eval_set.json. Open it and delete weak questions.")