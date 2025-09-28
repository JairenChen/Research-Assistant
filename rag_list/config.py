from pathlib import Path
import os 
# 路径
BASE_DIR = Path(__file__).resolve().parent  # 项目根：包含 config.py 的目录
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "store" / "chroma_index"

# 文本切分
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# OpenAI 模型（聊天与向量）
CHAT_MODEL = "gpt-5"
EMBEDDING_MODEL = "text-embedding-3-small"  # 或 text-embedding-3-small
TOP_K = 15
# OpenAI base (optional)
OPENAI_API_BASE = os.environ.get("OPENAI_API_BASE", None)


