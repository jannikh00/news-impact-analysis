"""Question-answering prompt and call shared by GraphRAG (graph_rag.py) and the vector-RAG baseline
(conventional_rag_qa.py), so both use the same instructions, the same LLM and the same generation
settings (common/llm_client.GENERATION). Only the retrieved context differs.
"""

from common import llm_client

QA_SYSTEM = """You answer questions about financial news using ONLY the context provided by a retrieval system.
- Use only facts that appear in the context. Do not use outside knowledge.
- Cite the supporting news articles by their ids in square brackets, e.g. [A06].
- If the context does not contain the information needed for part of the question, say so explicitly for that part.
- Market impact means the Information Impact Score (IIS, -3 .. +3) and the cumulative abnormal return (CAR) of Gilead's stock on that trading day, if the context gives them.

Answer with one JSON object only:
{"answer": "<complete answer, with [A..] citations>", "sources": ["A..", "..."]}"""

# The three evaluation questions, grounded in the 20 selected articles; identical for both systems.
QUESTIONS = [
    {"id": 1, "type": "direct relationship",
     "question": "Which companies or institutions has Kite Pharma partnered with?"},
    {"id": 2, "type": "event / multiple entities",
     "question": "Which regulators approved or recommended Yescarta, on which dates, and which news articles "
                 "reported these decisions?"},
    {"id": 3, "type": "multi-hop",
     "question": "Which company developed the product whose approval was reported in the news article "
                 "'Gilead Subsidiary Kite Announces FDA Approval For Yescarta', which company acquired that "
                 "developer, and what market impact was associated with the approval and with the acquisition?"},
]


def answer(question, context):
    msgs = [{"role": "system", "content": QA_SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}]
    r = llm_client.chat(msgs)
    obj = llm_client.extract_json(r["content"])
    if not (isinstance(obj, dict) and obj.get("answer")):
        r = llm_client.chat(msgs + [{"role": "assistant", "content": r["content"] or "(empty)"},
                                    {"role": "user", "content": "Reply with the JSON object only."}])
        obj = llm_client.extract_json(r["content"]) or {"answer": r["content"], "sources": []}
    return {"answer": obj.get("answer", ""), "sources": obj.get("sources", []), "raw": r["content"],
            "usage": r.get("usage", {}), "cached": r.get("cached", False)}
