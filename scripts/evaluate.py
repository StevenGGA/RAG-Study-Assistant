import argparse, json, os
from typing import List, Tuple
from dotenv import load_dotenv
from rouge_score import rouge_scorer

from src.retriever.index import get_client, get_embedding_function, get_collection, query as query_index
from src.models.generator import LocalGenerator

def load_questions(path: str) -> List[Tuple[str,str]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out.append((obj["question"], obj.get("answer","")))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True, help="JSONL with {question, answer}")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--persist", default=os.getenv("CHROMA_DIR", ".chromadb"))
    ap.add_argument("--collection", default="study_docs")
    args = ap.parse_args()
    load_dotenv()

    client = get_client(args.persist)
    emb_fn = get_embedding_function(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    col = get_collection(client, args.collection, emb_fn)
    gen = LocalGenerator(os.getenv("LLM_MODEL_NAME", "google/flan-t5-base"))

    questions = load_questions(args.questions)
    hit, total = 0, 0
    r_sum = 0.0
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

    for q, ref in questions:
        docs, metas, dists = query_index(col, q, k=args.k)
        total += 1
        # Retrieval hit if any doc contains the reference answer tokens
        if ref and any(ref.lower() in d.lower() for d in docs):
            hit += 1
        # Build generation
        contexts = []
        char_budget = int(os.getenv("MAX_CONTEXT_CHARS", "3000"))
        cur = 0
        for d in docs:
            if cur + len(d) <= char_budget:
                contexts.append(d); cur += len(d)
        if not contexts:
            pred = ""
        else:
            prompt = gen.build_prompt(q, contexts)
            pred = gen.generate(prompt)
        score = scorer.score(ref, pred).get("rougeL").fmeasure if ref else 0.0
        r_sum += score

    hit_rate = hit / total if total else 0.0
    rougeL = r_sum / total if total else 0.0

    print(json.dumps({
        "count": total,
        "retrieval@k_hit_rate": round(hit_rate, 4),
        "avg_rougeL_f": round(rougeL, 4)
    }, indent=2))

if __name__ == "__main__":
    main()
