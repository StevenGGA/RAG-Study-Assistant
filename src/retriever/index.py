import os
from typing import List, Dict, Any, Tuple
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

def get_client(persist_directory: str):
    client = chromadb.PersistentClient(path=persist_directory, settings=Settings(allow_reset=False))
    return client

def get_embedding_function(model_name: str):
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)

def get_collection(client, name: str, embedding_fn):
    try:
        col = client.get_collection(name=name)
    except Exception:
        col = client.create_collection(name=name, embedding_function=embedding_fn, metadata={"hnsw:space": "cosine"})
    return col

def add_texts(collection, docs: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
    collection.upsert(documents=docs, metadatas=metadatas, ids=ids)

def query(collection, question: str, k: int = 4) -> Tuple[List[str], List[Dict[str, Any]], List[float]]:
    res = collection.query(query_texts=[question], n_results=k, include=["documents", "metadatas", "distances"])
    docs = res["documents"][0] if res.get("documents") else []
    metas = res["metadatas"][0] if res.get("metadatas") else []
    dists = res["distances"][0] if res.get("distances") else []
    return docs, metas, dists
