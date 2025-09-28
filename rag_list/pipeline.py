import os, json, argparse
from pathlib import Path
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
from agents import classify_domain_from_chunks, summarize_with_evidence, translate_text
from config import INDEX_DIR, TOP_K, EMBEDDING_MODEL
from agents import get_llm
import tempfile

OUT_DIR = Path("./outputs_agents")
OUT_DIR.mkdir(exist_ok=True)
def load_chroma():
    # embedding_obj optional; Chroma can be loaded without it for retrieval if persisted.
    embedding_obj = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            openai_api_base=os.environ.get("OPENAI_API_BASE")
        )
    return Chroma(persist_directory=str(INDEX_DIR), embedding_function=embedding_obj)

def get_all_doc_ids(chroma):
    # Chroma doesn't expose docs listing uniformly across versions; we use persisted metadata files as fallback
    try:
        docs = chroma._collection.get(include=['metadatas','ids'])  # internal api, may vary
        metas = docs.get('metadatas', [])
        ids = [m.get('doc_id') or m.get('source') or i for i,m in enumerate(metas)]
        return ids
    except Exception:
        # fallback: read files in index dir to find source names (best-effort)
        files = list(Path(INDEX_DIR).rglob("*.parquet"))
        names = [f.stem for f in files]
        return names

def retrieve_top_k(chroma, doc_id, k=TOP_K):
    try:
        # prefer filter by doc_id (as stored in metadata)
        results = chroma.similarity_search(query=doc_id, k=k)  # best-effort: this finds semantically similar chunks
        return results
    except Exception:
        # ultimate fallback: call similarity_search with filename
        return chroma.similarity_search(query=doc_id, k=k)
def render_markdown_from_struct(struct: dict, out_dir="./outputs_agents"):
    """
    struct: dict containing:
      - doc_id
      - domain
      - summary (dict)
      - translation (dict)
    Returns: path to the markdown file
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    doc_id = struct.get("doc_id", "unknown")
    summary = struct.get("summary", {})
    translation = struct.get("translation", {})
    domain = struct.get("domain", {})

    # ---- TEMPLATE ----
    md_lines = []
    md_lines.append(f"# {summary.get('title') or 'Untitled'}")
    md_lines.append("")
    md_lines.append(f"**Doc ID:** {doc_id}")
    if summary.get("venue"):
        md_lines.append(f"**Venue:** {summary.get('venue')} ({summary.get('year','')})")
    if domain:
        md_lines.append(f"**Domains:** {json.dumps(domain, ensure_ascii=False)}")
    md_lines.append("")

    md_lines.append("## Research Summary")
    md_lines.append(summary.get("research_summary") or "N/A")
    if translation.get("research_summary"):
        md_lines.append("")
        md_lines.append("**[Translation]**")
        md_lines.append(translation["research_summary"])

    md_lines.append("")
    md_lines.append("## Methods")
    md_lines.append(summary.get("methods") or "N/A")
    if translation.get("methods"):
        md_lines.append("")
        md_lines.append("**[Translation]**")
        md_lines.append(translation["methods"])

    md_lines.append("")
    md_lines.append("## Innovations")
    if summary.get("innovations"):
        for i, item in enumerate(summary["innovations"], 1):
            md_lines.append(f"- {item}")
        if translation.get("innovations"):
            md_lines.append("")
            md_lines.append("**[Translations]**")
            for i, item in enumerate(translation["innovations"], 1):
                md_lines.append(f"- {item}")
    else:
        md_lines.append("N/A")

    md_lines.append("")
    md_lines.append("## Key Results")
    if summary.get("key_results"):
        for i, item in enumerate(summary["key_results"], 1):
            md_lines.append(f"- {item}")
    else:
        md_lines.append("N/A")

    md_lines.append("")
    md_lines.append("## Limitations")
    if summary.get("limitations"):
        for i, item in enumerate(summary["limitations"], 1):
            md_lines.append(f"- {item}")
    else:
        md_lines.append("N/A")

    md_lines.append("")
    md_lines.append("## References")
    if summary.get("references"):
        for r in summary["references"]:
            md_lines.append(f"- {r.get('ref_text','')} (page {r.get('page')})")
    else:
        md_lines.append("N/A")

    md_lines.append("")
    md_lines.append("## Evidence Map")
    if summary.get("evidence_map"):
        for k,v in summary["evidence_map"].items():
            md_lines.append(f"### {k}")
            for e in v:
                snippet = (e.get("snippet") or "").replace("\n"," ")
                md_lines.append(f"- Page {e.get('page')}, Chunk {e.get('chunk_id')}: {snippet}")
    else:
        md_lines.append("N/A")

    md_content = "\n".join(md_lines)
    md_path = out_dir / f"{doc_id}.md"
    md_path.write_text(md_content, encoding="utf-8")
    return md_path

def process_one_doc(chroma, doc_identifier, out_dir=OUT_DIR):
    print(f"[pipeline] processing {doc_identifier}")
    docs = retrieve_top_k(chroma, doc_identifier, k=TOP_K)
    if not docs:
        print(f"[pipeline] no chunks found for {doc_identifier}")
        return
    # build evidence list
    evidence = []
    for i,d in enumerate(docs):
        md = d.metadata
        evidence.append({
            "chunk_id": md.get("chunk_id") or f"c{i}",
            "page": md.get("page"),
            "score": getattr(d, "score", None),
            "text": d.page_content
        })

    # 2) domain classification using top few chunks' text
    snippets = [e["text"] for e in evidence[:8]]
    domain_res = classify_domain_from_chunks(snippets)

     # 3) summarization (structured) - include metadata
    # attempt to build metadata dict

    metadata = {"doc_id": doc_identifier, "title": None, "source": doc_identifier}
    summary_struct = summarize_with_evidence(metadata, evidence, max_length=800)

    # 4) translate key fields (title, research_summary, methods, innovations)

    translated = {}
    if isinstance(summary_struct, dict):
        for key in ("research_summary","methods"):
            if summary_struct.get(key):
                translated[key] = translate_text(summary_struct[key], target_language="zh")
            else:
                translated[key] = None
        # translate innovations list if present
        if summary_struct.get("innovations"):
            translated["innovations"] = [translate_text(x, target_language="zh") for x in summary_struct["innovations"]]
        else:
            translated["innovations"] = []
    else:
        # fallback
        translated = {"research_summary": None, "methods": None, "innovations":[]}

    # 5) combine into final struct
    final = {
        "doc_id": doc_identifier,
        "domain": domain_res,
        "summary": summary_struct,
        "translation": translated,
    }
    # 6) output JSON and MD
    out_json = Path(out_dir) / f"{doc_identifier}_agents.json"
    out_json.write_text(json.dumps(final, ensure_ascii=False, indent=2))
    # render markdown
    md_path = render_markdown_from_struct(final, out_dir=out_dir)
    print(f"[pipeline] output: {md_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc_id", type=str, default=None, help="process single doc identifier (filename or id)")
    args = parser.parse_args()    
    chroma = load_chroma()
    if args.doc_id:
        process_one_doc(chroma, args.doc_id)
    else:
        # process all: we will take top-k by querying popular terms; simpler: process a list of known sources
        print("[pipeline] processing all docs: retrieving by scanning metadata is not portable across Chroma versions")
        # simple manual: ask user to provide doc ids, or process a configured list in ./data
        from config import DATA_DIR
        pdfs = list(Path(DATA_DIR).glob("*.pdf"))
        for p in pdfs:
            identifier = p.name
            process_one_doc(chroma, identifier)


if __name__ == "__main__":
    main()