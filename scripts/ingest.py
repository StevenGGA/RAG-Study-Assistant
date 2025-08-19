import argparse, os, pathlib, re, uuid
from typing import List, Tuple, Dict, Any
from dotenv import load_dotenv
from pypdf import PdfReader

from src.retriever.index import get_client, get_embedding_function, get_collection, add_texts

def extract_text_from_pdf(path: pathlib.Path) -> str:
    try:
        reader = PdfReader(str(path))
        texts = []
        for page in reader.pages:
            t = page.extract_text() or ""
            texts.append(t)
        return "\n".join(texts)
    except Exception as e:
        print(f"[WARN] PDF parse failed for {path}: {e}")
        return ""

def read_text(path: pathlib.Path) -> str:
    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    else:
        return path.read_text(encoding="utf-8", errors="ignore")

def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> List[str]:
    # very simple char-based chunking that respects paragraph boundaries when possible
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    paras = text.split("\n\n")
    chunks = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 <= chunk_size:
            buf = (buf + "\n\n" + p).strip()
        else:
            if buf:
                chunks.append(buf)
            # if paragraph itself is too long, hard-split
            while len(p) > chunk_size:
                chunks.append(p[:chunk_size])
                p = p[chunk_size - overlap:]
            buf = p
    if buf:
        chunks.append(buf)

    # add overlaps
    out = []
    for i, ch in enumerate(chunks):
        if i == 0 or overlap <= 0:
            out.append(ch)
        else:
            prev = chunks[i-1]
            tail = prev[-overlap:]
            out.append(tail + ch)
    return out

def main():
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Folder containing pdf/txt/md files")
    ap.add_argument("--persist", default=os.getenv("CHROMA_DIR", ".chromadb"))
    ap.add_argument("--collection", default="study_docs")
    ap.add_argument("--embedding_model", default=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    args = ap.parse_args()

    client = get_client(args.persist)
    emb_fn = get_embedding_function(args.embedding_model)
    col = get_collection(client, args.collection, emb_fn)

    base = pathlib.Path(args.data)
    files = [p for p in base.rglob("*") if p.suffix.lower() in {".pdf", ".txt", ".md"}]
    if not files:
        print(f"[INFO] No files found under {base}")
        return

    for f in files:
        print(f"[INGEST] {f}")
        text = read_text(f)
        if not text.strip():
            print(f"[SKIP] empty: {f}")
            continue
        pieces = chunk_text(text)
        ids = [f"{f.name}-{i}-{uuid.uuid4().hex[:8]}" for i in range(len(pieces))]
        metas = [{
            "source": str(f),
            "chunk_index": i
        } for i in range(len(pieces))]
        add_texts(col, pieces, metas, ids)
    print("[DONE] Ingestion completed.")

if __name__ == "__main__":
    main()
