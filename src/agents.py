import logging
from typing import Dict, List
from google import genai
from src.config import GOOGLE_API_KEY, GEMINI_MODEL
from src.vector_store import similarity_search
from src.rag_pipeline import build_context

logger = logging.getLogger(__name__)
_genai_client = None

def _get_client():
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    return _genai_client

def _call_gemini(prompt: str) -> str:
    return _get_client().models.generate_content(model=GEMINI_MODEL, contents=prompt).text

class PlannerAgent:
    def plan(self, question: str) -> List[str]:
        prompt = f"""You are a Planning Agent. Break the question into 2-4 short search sub-queries.
Return a numbered list only, nothing else.

QUESTION: {question}"""
        raw = _call_gemini(prompt)
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        queries = []
        for line in lines:
            for prefix in ["1.","2.","3.","4.","-","•"]:
                if line.startswith(prefix):
                    line = line[len(prefix):].strip()
                    break
            if line:
                queries.append(line)
        return queries or [question]

class RetrieverAgent:
    def retrieve(self, question: str) -> str:
        docs = similarity_search(question, k=5)
        if not docs:
            return ""
        return build_context(docs)

class ValidatorAgent:
    def validate(self, question: str, context: str, draft: str) -> str:
        prompt = f"""You are a Validation Agent. Check if the draft answer is grounded in the context.
Fix any hallucinations. Start with "✅ Validated" or "⚠️ Corrected".

QUESTION: {question}
CONTEXT: {context}
DRAFT: {draft}

FINAL ANSWER:"""
        try:
            return _call_gemini(prompt)
        except Exception as exc:
            logger.error("ValidatorAgent error: %s", exc)
            return draft

class AgentOrchestrator:
    def __init__(self):
        self.planner = PlannerAgent()
        self.retriever = RetrieverAgent()
        self.validator = ValidatorAgent()

    def run(self, question: str) -> Dict:
        steps = []
        sub_queries = self.planner.plan(question)
        steps.append({"stage": "Planner", "output": sub_queries})
        context_parts = [ctx for sq in sub_queries if (ctx := self.retriever.retrieve(sq))]
        context = "\n\n---\n\n".join(context_parts)
        steps.append({"stage": "Retriever", "output": f"Retrieved {len(context_parts)} context blocks"})
        if not context.strip():
            docs = similarity_search(question, k=5)
            context = build_context(docs)
        draft_prompt = f"""Answer ONLY using this context. Cite sources.

QUESTION: {question}
CONTEXT: {context}
ANSWER:"""
        try:
            draft = _call_gemini(draft_prompt)
        except Exception as exc:
            draft = f"Error: {exc}"
        steps.append({"stage": "Drafter", "output": "Draft generated"})
        final = self.validator.validate(question, context, draft)
        steps.append({"stage": "Validator", "output": "Answer validated"})
        return {"answer": final, "plan": sub_queries, "context": context, "agent_steps": steps}
