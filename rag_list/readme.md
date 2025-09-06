## 目录结构

rag_lit/ \
 ├─ data/ # 你的 PDF 放这里 \
 ├─ store/ # 向量库索引 \
 ├─ ingest.py # 文献解析 & 建库 \
 ├─ rag_qa.py # 提问接口\
 ├─ config.py \  # 相关配置变量
 ├─ requirements.txt \ # 依赖库
 ├─ README.md

## 使用流程

- 把 PDF 放到 data/
- python ingest.py → 生成 store/chroma_index/
- python rag_qa.py → 提问

## 环境变量（必须）

### Linux

```
export OPENAI_API_KEY="key值"

export OPENAI_API_BASE="https://api.openaicom/v1"
```

### Windows

> 注：需要管理员权限在终端设置永久环境变量

```
setx /m OPENAI*API_KEY "你的\_key*值"
setx /m OPENAI_API_BASE "https://api.openai.com/v1"
```
