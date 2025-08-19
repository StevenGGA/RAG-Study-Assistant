import os
from typing import List
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

_DEFAULT = "google/flan-t5-base"

class LocalGenerator:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("LLM_MODEL_NAME", _DEFAULT)
        # For small boxes you may switch to google/flan-t5-small
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.pipe = pipeline("text2text-generation", model=self.model, tokenizer=self.tokenizer)

    def build_prompt(self, question: str, contexts: List[str]) -> str:
        ctx_block = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])
        system = (
            "You are a helpful study assistant. Answer the question using ONLY the provided context. "
            "If the answer is not contained, say \"I don't have enough information in the materials to answer.\" "
            "Cite the sources with bracket numbers like [1], [2]."
        )
        prompt = f"{system}\n\nContext:\n{ctx_block}\n\nQuestion: {question}\nAnswer:"
        return prompt

    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        out = self.pipe(prompt, max_new_tokens=max_new_tokens, do_sample=False)[0]["generated_text"]
        return out

# --- Optional: OpenAI generator (disabled by default) ---
# If you prefer to use OpenAI as the generator, install openai>=1.0 and set OPENAI_API_KEY in env,
# then uncomment code below and switch in src/app/main.py.
#
# from openai import OpenAI
# class OpenAIGenerator:
#     def __init__(self, model: str = "gpt-4o-mini"):
#         self.client = OpenAI()
#         self.model = model
#     def build_prompt(self, question: str, contexts: List[str]) -> str:
#         ctx_block = "\n\n".join([f"[{i+1}] {c}" for i, c in enumerate(contexts)])
#         return f"Use ONLY this context:\n{ctx_block}\n\nQ: {question}\nA:"
#     def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
#         resp = self.client.chat.completions.create(
#             model=self.model,
#             messages=[{"role":"system","content":"Be concise and cite [1],[2] etc."},
#                       {"role":"user","content":prompt}],
#             max_tokens=max_new_tokens,
#             temperature=0.0
#         )
#         return resp.choices[0].message.content.strip()
