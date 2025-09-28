"""
    解析 PDF → 切分 → 建 向量库
"""
import os
import hashlib
from pathlib import Path
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from config import DATA_DIR, INDEX_DIR, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL
import json 
def _doc_id_from_path(path: Path):
    h = hashlib.sha256(str(p.resolve()).encode("utf-8")).hexdigest()
    return f"doc_{h[:12]}"

def extract_pdf_pages(path: Path):
    """逐页提取文本，保留文件名/页码 元数据。"""
    doc = fitz.open(path)
    for page_i in range(len(doc)):
        page = doc.load_page(page_i)
        text = page.get_text("text")
        if text and text.strip():
            yield (i + 1, text)
    doc.close()
def make_chunk_id(doc_id, page, idx):
    return f"{doc_id}_p{page}_c{idx}"



def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = list(DATA_DIR.glob("*.pdf"))

    assert pdfs, f"在 {DATA_DIR.resolve()}下没有找到 PDF 文件。"

   
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n\n", "\n", "。", ";", ";", ". ", " "]
    )
    texts, metas = [], []
    documents = []  # langchain Documents if needed


    for pdf in pdfs:
        doc_id = _doc_id_from_path(pdf)
        for page_num, page_text in extract_pdf_pages(pdf):
            chunks = splitter.split_text(page_text)
            for idx, ch in enumerate(chunks, start=1):
                chunk_id = make_chunk_id(doc_id, page_num, idx)
                meta = {
                    "doc_id": doc_id,
                    "page": page_num,
                    "chunk_id": chunk_id,
                    "source": pdf.name
                }
                texts.append(ch)
                metas.append(meta)
                documents.append(Document(page_text=ch, metadata=meta))

    # openai embeddings

    embeddings = OpenAIEmbeddings(
        model_name=EMBEDDING_MODEL,
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
        openai_api_base=os.environ.get("OPENAI_API_BASE")
    )

    vs =Chroma.from_documents(
        documents,
        embedding=embeddings,
        metadatas=metas,
        persist_directory=str(INDEX_DIR),
    )
    vs.persist()
    print(f"[OK] 索引已保存：{INDEX_DIR.resolve()} | 文本块：{len(texts)}")

if __name__ == "__main__":
    main()