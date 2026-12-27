# -*- coding: utf-8 -*-
"""
RAG 引擎
- 将知识库问题向量化（embedding）并写入 Chroma 向量库，同时保存 metadata。
- 用户提问时进行向量检索（retrieval），再基于检索结果生成回答（generation）。
"""

import hashlib
import os

# 国内网络访问 HuggingFace 可能超时，默认走镜像站（可用环境变量 HF_ENDPOINT 覆盖）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 禁用 transformers 的 TensorFlow 后端（本机仅需 PyTorch，避免触发 h5py/keras 兼容问题）
os.environ.setdefault("USE_TF", "0")
# 禁用 hf-xet 加速组件（部分环境会导致大文件下载卡住）并关闭 symlink 警告
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from knowledge_base import KNOWLEDGE_BASE

# 向量库持久化目录（运行后会产生 chroma.sqlite3 等文件）
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "customer_service_kb"

# 本地模型目录（运行 download_model.py 下载后存在，可离线秒加载）
_LOCAL_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "bge-small-zh-v1.5"
)

# 可通过环境变量 EMBEDDING_MODEL 更换向量模型。
# 默认优先使用本地模型（若已下载），否则从 HuggingFace 镜像下载 bge-small-zh-v1.5（~95MB、加载快、中文好）。
DEFAULT_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    _LOCAL_MODEL_DIR if os.path.isdir(_LOCAL_MODEL_DIR) else "BAAI/bge-small-zh-v1.5",
)


class SentenceTransformerEmbedding:
    """
    基于 sentence-transformers 的语义向量化函数（主后端，中文语义匹配效果好）。
    """

    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def __call__(self, input):
        vecs = self._model.encode(
            list(input),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vecs.tolist()

    def name(self):
        return "sentence-transformers"

    def get_config(self):
        return {"model_name": self.model_name}

    @staticmethod
    def build_from_config(config):
        return SentenceTransformerEmbedding(config["model_name"])


class HashEmbeddingFunction:
    """
    离线兜底向量化函数（无需联网下载模型）。
    结合 jieba 分词 + 字符 n-gram，用哈希生成固定维度向量并做 L2 归一化，
    保证余弦相似度可用，同时兼容中文同义/近义表达的匹配。
    """

    def __init__(self, n_features=384):
        self.n_features = n_features
        try:
            import jieba
            import logging as _logging
            jieba.setLogLevel(_logging.WARNING)  # 关闭 jieba 首次加载的日志
            self._jieba = jieba
        except Exception:  # noqa: BLE001
            self._jieba = None

    def _embed_one(self, text):
        text = text.lower()
        vec = [0.0] * self.n_features
        tokens = []

        # 1) jieba 分词（若可用）
        if self._jieba is not None:
            tokens += [w for w in self._jieba.cut(text) if w.strip()]

        # 2) 字符二元组、三元组
        for n in (2, 3):
            for i in range(len(text) - n + 1):
                tokens.append(text[i:i + n])

        for token in tokens:
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.n_features] += 1.0

        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def __call__(self, input):
        return [self._embed_one(t) for t in input]

    def name(self):
        return "hash-jieba-embedding"

    def get_config(self):
        return {"n_features": self.n_features}

    @staticmethod
    def build_from_config(config):
        return HashEmbeddingFunction(n_features=int(config.get("n_features", 384)))


class RAGEngine:
    def __init__(self, model_name=None):
        self.model_name = model_name or DEFAULT_MODEL
        self.embedding_backend = ""
        self.client = None
        self.collection = None

        self.embedding_fn = self._build_embedding_fn()
        self.backend_marker = (
            "sentence-transformers"
            if self.embedding_backend.startswith("sentence-transformers")
            else "hash"
        )
        # 不同后端的相似度分布不同，据此设置“是否相关”的阈值
        self.threshold = 0.5 if self.backend_marker == "sentence-transformers" else 0.25
        self._init_collection()
        self._ensure_populated()

    # ---------- 向量化 ----------
    def _build_embedding_fn(self):
        """优先使用 sentence-transformers 语义模型，失败则退回离线哈希向量化。"""
        try:
            fn = SentenceTransformerEmbedding(self.model_name)
            _ = fn(["测试"])  # 触发一次加载，提前暴露错误
            self.embedding_backend = f"sentence-transformers（{self.model_name}）"
            return fn
        except Exception as e:  # noqa: BLE001
            self.embedding_backend = f"离线哈希向量化（兜底模式，原因：{e}）"
            return HashEmbeddingFunction()

    # ---------- 向量库 ----------
    def _init_collection(self):
        import logging
        import chromadb
        from chromadb.config import Settings
        # 关闭 chromadb 遥测日志（避免 posthog 版本不兼容带来的报错噪音）
        logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
        self.client = chromadb.PersistentClient(
            path=DB_PATH,
            settings=Settings(anonymized_telemetry=False),
        )
        # 在 get_or_create 之前先检查现有向量库的后端标记，
        # 若与当前不一致则删除重建（避免不同维度的新旧向量混用）。
        try:
            existing = self.client.get_collection(COLLECTION_NAME)
            stored = (existing.metadata or {}).get("embedding_backend")
            if stored != self.backend_marker:
                self.client.delete_collection(COLLECTION_NAME)
        except Exception:  # noqa: BLE001
            pass  # 向量库尚不存在，正常往下走
        self.collection = self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine", "embedding_backend": self.backend_marker},
        )

    def _ensure_populated(self):
        """首次运行时把知识库写入向量库（每个条目 = 文档 + embedding + metadata）。"""
        if self.collection.count() > 0:
            return
        ids, documents, metadatas = [], [], []
        for item in KNOWLEDGE_BASE:
            ids.append(item["id"])
            # 向量化文本 = 标准问题 + 关键词，增强同义/近义表达的匹配能力
            documents.append(f"{item['question']} {item['keywords']}")
            metadatas.append({
                "question": item["question"],
                "answer": item["answer"],
                "category": item["category"],
                "keywords": item["keywords"],
            })
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    # ---------- 检索 ----------
    def retrieve(self, question, top_k=3):
        """向量检索，返回与问题最相似的知识条目（含相似度分数）。"""
        res = self.collection.query(
            query_texts=[question],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        retrieved = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            retrieved.append({
                "question": meta["question"],
                "answer": meta["answer"],
                "category": meta["category"],
                "keywords": meta["keywords"],
                "similarity": round(1 - dist, 4),  # cosine 空间：相似度 = 1 - 距离
            })
        return retrieved

    # ---------- 生成 ----------
    def ask(self, question, top_k=3):
        """
        完整 RAG 流程：检索 -> 生成。
        简易版生成策略：取最相似条目直接返回答案；相似度过低则给出兜底话术。
        """
        retrieved = self.retrieve(question, top_k=top_k)
        if not retrieved:
            return "抱歉，我暂时没有理解您的问题，您可以换个说法再问我一次哦～", retrieved

        top = retrieved[0]
        if top["similarity"] < self.threshold:
            answer = (
                "抱歉，这个问题我暂时还不太确定。您也可以咨询人工客服（9:00～21:00）。\n"
                f"我猜您可能想问：「{top['question']}」？"
            )
        else:
            answer = top["answer"]
        return answer, retrieved

    # ---------- 数据查看（用于展示 embedding-metadata） ----------
    def get_collection_data(self):
        """返回向量库中所有条目的 id / 文档 / metadata / embedding。"""
        return self.collection.get(
            include=["documents", "metadatas", "embeddings"]
        )

    def stats(self):
        return {
            "collection": COLLECTION_NAME,
            "count": self.collection.count(),
            "backend": self.embedding_backend,
            "model": self.model_name,
            "db_path": DB_PATH,
        }


# 全局单例
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine


if __name__ == "__main__":
    engine = get_engine()
    print("向量化后端：", engine.embedding_backend)
    print("知识库条目数：", engine.collection.count())
    q = "多久发货"
    ans, docs = engine.ask(q)
    print("问：", q)
    print("答：", ans)
    for d in docs:
        print(f"  - [{d['similarity']}] {d['question']}")
