import argparse
from typing import List
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_deepseek import ChatDeepSeek
import chromadb
from openai import OpenAI

# 初始化embedding模型
embedding_model = SentenceTransformer("shibing624/text2vec-base-chinese")

# 初始化chromadb客户端， 用途： 将向量化后的数据存储到本地
chroma_client = chromadb.PersistentClient(path="chroma_db")

# 初始化collection
collection = chroma_client.get_or_create_collection(name="knowledge_base")

def split_into_chunks(input_file: str) -> List[str]:
    """"
    对知识库文件内容按照两个换行符进行分割，返回一个列表
    Args:
        input_file (str): 知识库文件路径

    Returns:
        List[str]: 按照两个换行符进行分割后的列表
    """
    with open(input_file, "r", encoding="utf-8") as f:
        text = f.read()
    return [chunk for chunk in text.split("\n\n")]

def embed_chunks(chunks: List[str]) -> List[float]:
    """"
    对chunks进行向量化
    Args:
        chunks (List[str]): 按照两个换行符进行分割后的列表

    Returns:
        List[float]: 向量化后的列表
    """
    return embedding_model.encode(chunks).tolist()

def save_embeddings(chunks: List[str], embeddings: List[float]) -> None:
    """将向量化后的数据存储到本地

    Args:
        chunks (List[str]): 按照两个换行符进行分割后的列表
        embeddings (List[float]): 向量化后的列表
    """
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=chunks,
        embeddings=embeddings,
    )

def retrieve_chunks(query: str, top_k: int) -> List[str]:
    """根据查询内容，从本地数据库中检索出相关的数据
    Args:
        query (str): 查询内容
        top_k (int): 检索结果数量
    """
    query_embedding = embed_chunks([query])
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )
    print(results)
    return results['documents'][0]

def rerank(query: str, chunks: List[str], top_k: int) -> List[str]:
    """对召回内容进行重排， 选取重拍后前top_k的chunk

    Args:
        query (str): _description_
        chunks (List[str]): _description_
        top_k (int): _description_

    Returns:
        List[str]: _description_
    """
    cross_encoder = CrossEncoder('cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
    pairs = [(query, chunk) for chunk in chunks]
    scores = cross_encoder.predict(pairs)

    scored_chunks = list(zip(chunks, scores))
    scored_chunks.sort(key=lambda x: x[1], reverse=True)

    return [chunk for chunk, _ in scored_chunks][:top_k]
def generator(query: str, rerank_chunks: List[str]) -> str:
    import os
    from dotenv import load_dotenv
    load_dotenv(override=True)
    Api_key = os.getenv("Ali_bailian_API_KEY")
    Base_url = os.getenv("Ali_bailian_BASE_URL")
    # 初始化OpenAI客户端
    client = OpenAI(
        api_key=Api_key,
        base_url=Base_url,
    )
    system_prompt = f"""你是一位知识助手，请根据用户的问题和下列片段生成准确的回答。

用户问题: {query}

相关片段:
{"\n\n".join(rerank_chunks)}

请基于上述内容作答，不要编造信息。"""
    messages = [{"role": "user", "content": system_prompt}]
    completion = client.chat.completions.create(
        model="deepseek-v3.2-exp",
        messages=messages,
        extra_body={"enable_thinking": True},
        stream=True,
        stream_options={
            "include_usage": True
        },
    )
    reasoning_content = ""  # 完整思考过程
    answer_content = ""  # 完整回复
    is_answering = False  # 是否进入回复阶段

    for chunk in completion:
        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta

        # 只收集思考内容
        if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
            if not is_answering:
                reasoning_content += delta.reasoning_content

        # 收到content，开始进行回复
        if hasattr(delta, "content") and delta.content:
            if not is_answering:
                is_answering = True
            answer_content += delta.content
    return answer_content
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--retrieve_topK", type=int, required=True)
    parser.add_argument("--rerank_topK", type=int, required=True)
    parser.add_argument("--user_prompt", type=str, required=True)
    args = parser.parse_args()


    # up 前： 分片 + 索引
    chunks = split_into_chunks(args.input)
    embeddings_chunk = [embed_chunks(chunk) for chunk in chunks]

    ## 索引： 存储到chromadb数据库中
    save_embeddings(chunks, embeddings_chunk)

    # up后： 召回 + 重排 + 生成

    # 召回
    retrieved_chunks_content = retrieve_chunks(args.user_prompt, args.retrieve_topK)
    # 重排
    rerank_chunks = rerank(args.user_prompt, retrieved_chunks_content, args.rerank_topK)
    # 生成
    result = generator(args.user_prompt, rerank_chunks)
    print(result)

