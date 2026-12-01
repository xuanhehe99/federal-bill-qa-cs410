import csv
import json
import urllib.request
from pathlib import Path
from search import Searcher

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"


def ask_ollama(model, prompt):
    body = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as res:
        text = json.loads(res.read().decode("utf-8")).get("response", "").strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    return text


def main():
    questions = []
    seen = set()
    with open("eval/labels.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qid = row["question_id"].strip()
            if qid not in seen:
                seen.add(qid)
                q = row.get("question") or list(row.values())[1]
                questions.append((qid, q.strip()))

    searcher = Searcher.from_database()
    searcher.warm_up()

    out = []
    passed = 0

    for qid, question in questions:
        hits = searcher.search(question, k=8, method="hybrid")
        hits = [r for r in hits if not r.text.lstrip().startswith("[DELETED]")][:3]

        passages = "\n\n".join(
            f"[{i}] ({r.citation})\n{r.text[:3500].strip()}" for i, r in enumerate(hits, 1)
        )
        gen_prompt = (
            "Answer the question using only the bill passages below. "
            "Cite sources inline like [1] or [2]. If the passages don't cover it, say so.\n\n"
            f"{passages}\n\nQuestion: {question}\nAnswer:"
        )
        answer = ask_ollama("qwen3:8b", gen_prompt)

        check_prompt = f"Document:\n{passages}\n\nClaim:\n{answer}"
        verdict = ask_ollama("bespoke-minicheck", check_prompt)
        ok = verdict.lower().startswith("yes")
        if ok:
            passed += 1

        print(f"{qid}: supported={ok} ({verdict})")
        out.append({
            "question_id": qid,
            "question": question,
            "answer": answer,
            "citations": [r.citation for r in hits],
            "supported": ok,
            "minicheck": verdict,
        })

    Path("results").mkdir(exist_ok=True)
    with open("results/group3_eval.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Total supported: {passed}/{len(questions)}")


if __name__ == "__main__":
    main()
