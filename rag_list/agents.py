# agents.py
"""
Agents for pipeline:
- DomainClassificationAgent: classify domains from chunks
- SummarizationAgent: structured summarization (JSON) with evidence
- TranslateAgent: translate text (preserve technical terms)

Design decisions:
- Prompts are loaded as text and used as SystemMessage to avoid PromptTemplate.format {}
- Uses LangChain ChatOpenAI by default. If OPENAI_API_KEY not set, raises instructive error.
- Robust parsing of model responses to handle LangChain versions.
"""

from pathlib import Path
import os
import json
import warnings
from typing import List, Dict, Any, Optional

# LangChain imports (explicit submodules)
from langchain.chat_models import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from config import CHAT_MODEL
# try import tiktoken for encoding hint (optional)
try:
    import tiktoken
except Exception:
    tiktoken = None

# prompt files dir (assume exists)
PROMPT_DIR = Path(__file__).parent / "prompts"

# config-ish defaults (you can override via env or supply a config file)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", None)
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", None)


# ----------------------
# Utilities
# ----------------------
def safe_model_encoding_hint(model_name: str) -> None:
    """
    Try to look up model encoding to avoid tiktoken noisy warning.
    Not critical if tiktoken not installed.
    """
    if tiktoken is None:
        return
    try:
        # this may raise if model unknown
        _ = tiktoken.encoding_for_model(model_name)
    except Exception:
        warnings.warn(f"tiktoken: model '{model_name}' not recognized — falling back to cl100k_base encoding.")


def parse_llm_response(resp: Any) -> str:
    """
    Robustly extract plain text content from different possible LangChain Chat model return types.
    """
    # Case: LangChain newer versions may return BaseMessage-like or LLMResult
    try:
        # If resp is an AIMessage or similar
        if isinstance(resp, AIMessage):
            return resp.content
    except Exception:
        pass

    # If resp has .content attr (some wrappers)
    if hasattr(resp, "content") and isinstance(getattr(resp, "content"), str):
        return resp.content

    # If resp has 'generations' attribute (LLMResult) -> extract text
    gens = getattr(resp, "generations", None)
    if gens:
        try:
            # gens is list of list of Generation objects
            first = gens[0][0]
            text = getattr(first, "text", None) or str(first)
            return text
        except Exception:
            pass

    # If resp is a list or tuple of messages
    if isinstance(resp, (list, tuple)) and resp:
        first = resp[0]
        if hasattr(first, "content"):
            return first.content
        else:
            return str(first)

    # last resort
    return str(resp)


# ----------------------
# LLM factory
# ----------------------
def get_llm():
    """
    Return a LangChain chat model instance.
    Currently uses ChatOpenAI requiring OPENAI_API_KEY.
    Replace/extend this for local LLMs (text-generation-webui, llama.cpp REST, etc).
    """
    if OPENAI_API_KEY:
        # avoid tiktoken warning noise
        safe_model_encoding_hint(CHAT_MODEL)
        return ChatOpenAI(model=CHAT_MODEL, openai_api_key=OPENAI_API_KEY, openai_api_base=OPENAI_API_BASE)
    else:
        # For now, be explicit: instruct user to set OPENAI_API_KEY or implement local LLM call.
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set the env var to use ChatOpenAI, "
            "or modify get_llm() to call a local LLM (text-generation-webui/ollama/etc)."
        )


# ----------------------
# Agents
# ----------------------

def classify_domain_from_chunks(chunks_text: List[str], top_n: int = 1) -> Dict[str, Any]:
    """
    Classify research domain(s) from a list of snippets.
    Returns a dict, ideally JSON-parsed: {"labels":[...], "confidence":[...], "explanation":"..."}
    Fallback: {"label_text": "<raw model output>"}
    """
    llm = get_llm()
    prompt_path = PROMPT_DIR / "classify_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")

    # join snippets but limit length to avoid token explosion
    joined = "\n\n---\n\n".join(snippets for snippets in chunks_text[:12])

    # call chat model using system + human
    try:
        resp = llm([SystemMessage(content=system_prompt), HumanMessage(content=joined)])
    except TypeError:
        # older/newer LangChain versions might expect different call signatures
        try:
            resp = llm.predict_messages([SystemMessage(content=system_prompt), HumanMessage(content=joined)])
        except Exception as e:
            # last resort: call llm with concatenated string
            resp = llm(system_prompt + "\n\n" + joined)

    text_out = parse_llm_response(resp)

    # try parse JSON
    try:
        parsed = json.loads(text_out)
        return parsed
    except Exception:
        return {"label_text": text_out.strip()}


def summarize_with_evidence(metadata: Dict[str, Any], evidence_chunks: List[Dict[str, Any]], max_length: int = 800) -> Dict[str, Any]:
    """
    Summarize paper with evidence. Expects:
      metadata: {"doc_id":..., "title":..., "source": filename}
      evidence_chunks: [{"chunk_id","page","text","score"}, ...]
    Returns: structured dict (parsed JSON from model) or {"raw": <text>}
    """
    llm = get_llm()
    prompt_path = PROMPT_DIR / "summarize_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")

    # prepare evidence items (truncate snippet)
    evid = []
    for c in evidence_chunks[:20]:  # cap to 20 pieces
        snippet = (c.get("text") or "")[:1000].replace("\n", " ")
        evid.append({
            "chunk_id": c.get("chunk_id"),
            "page": c.get("page"),
            "score": c.get("score"),
            "snippet": snippet
        })

    payload = {
        "metadata": metadata,
        "evidence": evid
    }

    # send system as system prompt, payload as human message (stringified JSON)
    human_content = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        resp = llm([SystemMessage(content=system_prompt), HumanMessage(content=human_content)])
    except TypeError:
        try:
            resp = llm.predict_messages([SystemMessage(content=system_prompt), HumanMessage(content=human_content)])
        except Exception:
            resp = llm(system_prompt + "\n\n" + human_content)

    text_out = parse_llm_response(resp)

    # try parse JSON
    try:
        parsed = json.loads(text_out)
        return parsed
    except Exception:
        # sometimes model returns JSON followed by commentary; try to extract first JSON object
        import re
        m = re.search(r"(\{.*\})", text_out, re.S)
        if m:
            try:
                parsed = json.loads(m.group(1))
                return parsed
            except Exception:
                pass
        return {"raw": text_out.strip()}


def translate_text(text: str, target_language: str = "zh") -> str:
    """
    Translate text to target_language. Returns translated text (string).
    """
    llm = get_llm()
    prompt_path = PROMPT_DIR / "translate_prompt.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")

    human_payload = json.dumps({"text": text, "target_language": target_language}, ensure_ascii=False)
    try:
        resp = llm([SystemMessage(content=system_prompt), HumanMessage(content=human_payload)])
    except TypeError:
        try:
            resp = llm.predict_messages([SystemMessage(content=system_prompt), HumanMessage(content=human_payload)])
        except Exception:
            resp = llm(system_prompt + "\n\n" + human_payload)

    text_out = parse_llm_response(resp)
    return text_out.strip()


# ----------------------
# If run as script, small demo (requires OPENAI_API_KEY)
# ----------------------
if __name__ == "__main__":
    # quick local demo (will raise if OPENAI_API_KEY not set)
    demo_snippets = [
        "We propose a new edge-aware transformer for forgery detection that fuses low-level features and high-level context.",
        "Experiments on CASIAv2 and NIST show 4% improvement over baseline.",
        "We introduce a novel loss term for edge consistency."
    ]
    print("=== classify demo ===")
    print(classify_domain_from_chunks(demo_snippets))

    print("\n=== summarize demo ===")
    demo_meta = {"doc_id": "demo", "title": "Demo Paper", "source": "demo.pdf"}
    demo_evidence = [{"chunk_id":"c1","page":1,"text":demo_snippets[0],"score":0.95},
                     {"chunk_id":"c2","page":2,"text":demo_snippets[1],"score":0.93},
                     {"chunk_id":"c3","page":3,"text":demo_snippets[2],"score":0.9}]
    print(summarize_with_evidence(demo_meta, demo_evidence))

    print("\n=== translate demo ===")
    print(translate_text("This paper proposes a novel approach for image forgery.", "zh"))
