import os
from langchain.chat_models import ChatOpenAI
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from config import INDEX_DIR, CHAT_MODEL, EMBEDDING_MODEL, TOP_K

ANSWER_PROMPT = PromptTemplate.from_template(
    """ 你是一名科研助理。回答问题时允许识别“不同术语的同义词/缩写/大小写变体”。
        例如 IML = image manipulation localization。主要依据提供的文献片段回答问题。
        若证据不足，请明确说明“依据当前库未查到”。

问题：{question}

已检索到的文献片段（含来源与页码）：
{contexts}

请给出：
1) 直接、准确的回答（必要时分点作答）
2) 关键引用（以[序号]形式标注），并在结尾列出引用：比如 [1] 文件名 p.页码

回答："""
)

def format_context(docs):
    lines = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown.pdf")
        page = d.metadata.get("page", "?")
        snippet = d.page_content.replace("\n", " ").strip()
        snippet = snippet[:800] + ("..." if len(snippet) > 800 else "")
        lines.append(f"[{i}] ({src} p.{page}) {snippet}")
    return "\n\n".join(lines)

def main():
    embeddings = OpenAIEmbeddings(
        model = EMBEDDING_MODEL,
        openai_api_key = os.environ.get("OPENAI_API_KEY"),
        openai_api_base = os.environ.get("OPENAI_API_BASE")
    )

    vs = Chroma(
        persist_directory = str(INDEX_DIR),
        embedding_function = embeddings
    )

    llm = ChatOpenAI(
        model = CHAT_MODEL,
        openai_api_key = os.environ.get("OPENAI_API_KEY"),
        openai_api_base = os.environ.get("OPENAI_API_BASE")
    )

    chain = LLMChain(
        llm = llm,
        prompt = ANSWER_PROMPT
    )
    print("RAG-问答就绪，输入问题（回车提交，空行退出）")
    while True:
        q = input("\nQ> ").strip()
        if not q:
            break
        docs = vs.similarity_search(q, k = TOP_K)
        contexts = format_context(docs)
        
        out = chain.run(question = q, contexts = contexts)
        print("\n--- Answer ---\n")
        print(out)
        print("\n--- References ---\n")
        for i, d in enumerate(docs, 1):
            print(f"[{i}] {d.metadata.get('source','?')} p.{d.metadata.get('page','?')}")
if __name__ == "__main__":
    main()