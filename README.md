# 🤖 简易智能客服系统（Streamlit + RAG + 向量知识库）

基于 **RAG（检索增强生成）** 的简易智能客服系统，使用 **Streamlit** 做前端、**Chroma** 做向量数据库，实现：

- 📚 知识库向量化（embedding）与 metadata 存储
- 🔍 向量相似度检索（retrieval）
- 💬 基于检索结果生成回答（generation）

## ⚡ 快速启动

### 方式一：一键脚本（推荐）

1. **首次运行**：双击 `setup.bat`（安装依赖 + 预下载模型 + 构建向量库）
2. **以后每次**：双击 `start.bat` 即可启动，浏览器会自动打开 `http://localhost:8501`

### 方式二：手动命令

```bash
pip install -r requirements.txt        # 安装依赖
python -m streamlit run app.py         # 启动
```

> ⚠️ 请使用 `python -m streamlit run app.py` 启动（本机 `streamlit` 命令可能损坏，直接敲 `streamlit run` 会报错）。

## 项目结构

```
智能客服/
├── app.py              # Streamlit 前端（对话页 + 向量知识库页）
├── rag_engine.py       # RAG 引擎（向量化 / 存储 / 检索 / 生成）
├── knowledge_base.py   # 知识库（FAQ 语料，可自行扩充）
├── download_model.py   # 模型下载脚本（直连国内镜像，可靠）
├── requirements.txt    # 依赖
├── setup.bat           # 一键安装 + 下载模型 + 构建向量库
├── start.bat           # 一键启动
├── models/             # 已下载的向量模型（本地加载，无需联网）
└── chroma_db/          # 向量库（含 chroma.sqlite3）
```

## 向量模型

默认使用 **`BAAI/bge-small-zh-v1.5`**（约 95MB，中文语义效果好、加载快、适合快速启动）。

- 模型已下载到本地 `models/bge-small-zh-v1.5/`，程序会**优先从本地加载**（秒开、无需联网）。
- 若本地无模型，程序会从 HuggingFace 镜像自动下载；也可手动运行 `python download_model.py` 下载。
- 如果完全无法联网，程序会**自动退回离线哈希向量化**（jieba 分词 + 字符 n-gram），仍可完整演示 RAG 流程。
- 更换模型：设置环境变量后重启即可，程序会自动重建向量库。

```bash
# Windows PowerShell
$env:EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
python -m streamlit run app.py
```

## 对应作业的三张截图

| 作业要求 | 在哪个页面截图 |
| --- | --- |
| 1. Streamlit 前端主页面 | 侧边栏选「💬 智能客服对话」（含侧边栏） |
| 2. RAG 知识库对话记录 | 对话页中展开每条回答下的「🔍 查看 RAG 检索到的知识」 |
| 3. 向量知识库 embedding-metadata 数据 | 侧边栏选「🧬 向量知识库 (embedding-metadata)」 |

## 修改 / 扩展知识库

编辑 `knowledge_base.py` 中的 `KNOWLEDGE_BASE` 列表，增加或修改条目后，删除 `chroma_db/` 目录重新运行即可重建向量库（程序也会在检测到模型后端变化时自动重建）。

## 常见问题

- **首次启动较慢**：首次需下载模型、构建向量库，请耐心等待；之后启动很快。
- **端口占用**：`python -m streamlit run app.py --server.port 8502` 换端口。
- **Python 版本**：建议 Python 3.9 ~ 3.11。
