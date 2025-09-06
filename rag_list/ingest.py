"""
    解析 PDF → 切分 → 建 向量库
"""
import os
from pathlib import Path
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from config import DATA_DIR, INDEX_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL

def extract_pdf_text_with_meta(path: Path):
    """逐页提取文本，保留文件名/页码 元数据。"""
    doc = fitz.open(path)
    for page_i in range(len(doc)):
        page = doc.load_page(page_i)
        text = page.get_text("text")
        if text and text.strip():
            yield {
                "text": text,
                "metadata": {"source": path.name, "page": page_i + 1}
            }
    doc.close()

def main():
    pdfs = list(DATA_DIR.glob("*.pdf"))
    assert pdfs, f"在 {DATA_DIR.resolve()}下没有找到 PDF 文件。"
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n\n", "\n", "。", ";", ";", ". ", " "]
    )
    texts, metas = [], []

    for pdf in pdfs:
        for item in extract_pdf_text_with_meta(pdf):
            chunks = splitter.split_text(item["text"])
            for ch in chunks:
                texts.append(ch)
                metas.append(item["metadata"])
    

    # openai embeddings

    embeddings = OpenAIEmbeddings(
        model_name=EMBEDDING_MODEL,
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        openai_api_base=os.environ.get("OPENAI_API_BASE")
    )

    vs =Chroma.from_texts(
        texts,
        embedding=embeddings,
        metadatas=metas,
        persist_directory=str(INDEX_DIR),
    )
    vs.persist()
    print(f"[OK] 索引已保存：{INDEX_DIR.resolve()} | 文本块：{len(texts)}")

if __name__ == "__main__":
    main()