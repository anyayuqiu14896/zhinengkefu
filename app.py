# -*- coding: utf-8 -*-
"""
智能客服 —— Streamlit 前端
启动方式：python -m streamlit run app.py
"""

import pandas as pd
import streamlit as st

from rag_engine import get_engine

st.set_page_config(page_title="智能客服", page_icon="🤖", layout="wide")


# ---------------- 初始化 ----------------
@st.cache_resource
def load_engine():
    return get_engine()


engine = load_engine()
stats = engine.stats()

if "messages" not in st.session_state:
    st.session_state.messages = []


def add_greeting():
    if not st.session_state.messages:
        st.session_state.messages.append({
            "role": "assistant",
            "content": "您好，我是智能客服小助手 🤖，很高兴为您服务！\n"
                       "您可以问我：发货时间、物流时效、退换货、会员权益、优惠券、支付、发票等问题～",
            "retrieved": [],
        })


def render_retrieved(retrieved):
    """展示 RAG 检索到的知识（含向量相似度）。"""
    with st.expander("🔍 查看 RAG 检索到的知识（向量相似度）"):
        rows = [{
            "相似度": r["similarity"],
            "分类": r["category"],
            "相似问题": r["question"],
            "知识答案": r["answer"],
        } for r in retrieved]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.title("🤖 智能客服")
    st.markdown("基于 **RAG + 向量知识库** 的简易智能客服系统")
    st.divider()

    page = st.radio(
        "页面导航",
        ["💬 智能客服对话", "🧬 向量知识库 (embedding-metadata)"],
    )

    st.divider()
    st.markdown("### 📚 知识库信息")
    st.write(f"- 向量库：`{stats['collection']}`")
    st.write(f"- 知识条目：**{stats['count']}** 条")
    st.write(f"- 向量化后端：{stats['backend']}")
    st.write(f"- 存储路径：`{stats['db_path']}`")

    st.divider()
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        add_greeting()
        st.rerun()
    st.caption("作业演示项目 · Streamlit + Chroma + RAG")


# ================= 页面 1：对话 =================
if page == "💬 智能客服对话":
    add_greeting()

    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("retrieved"):
                render_retrieved(msg["retrieved"])

    # 输入框（置于主区域顶层）
    if prompt := st.chat_input("请输入您想咨询的问题…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("正在检索知识库…"):
                answer, retrieved = engine.ask(prompt)
            st.markdown(answer)
            if retrieved:
                render_retrieved(retrieved)
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "retrieved": retrieved,
        })

# ================= 页面 2：向量知识库 =================
else:
    st.markdown("## 🧬 向量知识库数据（embedding + metadata）")
    st.markdown("下面展示 Chroma 向量库中每个知识条目的 **文档、元数据（metadata）与向量（embedding）**。")

    data = engine.get_collection_data()
    ids = data["ids"]
    documents = data["documents"]
    metadatas = data["metadatas"]
    embeddings = data["embeddings"]

    rows = []
    for i in range(len(ids)):
        emb = embeddings[i] if embeddings else []
        dim = len(emb)
        # 展示权重（绝对值）最大的 5 个分量，便于直观查看向量
        top_idx = sorted(range(dim), key=lambda j: -abs(emb[j]))[:5]
        preview = ", ".join(f"[{j}]{emb[j]:.3f}" for j in top_idx)
        rows.append({
            "id": ids[i],
            "文档(向量化文本)": documents[i],
            "标准问题": metadatas[i]["question"],
            "分类": metadatas[i]["category"],
            "关键词": metadatas[i]["keywords"],
            "答案(metadata.answer)": metadatas[i]["answer"],
            "向量维度": dim,
            "embedding(权重最大的5维)": preview,
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=520)

    st.divider()
    st.markdown("### 📄 单条完整数据（原始 JSON）")
    idx = st.selectbox("选择条目", range(len(ids)),
                       format_func=lambda i: f"{ids[i]} · {metadatas[i]['category']}")
    sample = {
        "id": ids[idx],
        "document": documents[idx],
        "metadata": metadatas[idx],
        "embedding": (embeddings[idx] if embeddings else []),
    }
    st.json(sample)
