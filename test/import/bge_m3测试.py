# test/bge_m3测试.py

from app.core.logger import logger
from app.lm.embedding_utils import get_bge_m3_ef

# 加载BGE-M3模型单例
model = get_bge_m3_ef()

# 模型编码生成向量，返回dense（稠密向量）+sparse（CSR格式稀疏向量）
# texts = ["测试", "hello"]
texts = ["HAK180烫金机"]
embeddings = model.encode_documents(texts)

logger.debug(f"获取成功！")
logger.debug(embeddings)

# 稠密向量获取
dense_obj = embeddings["dense"]
logger.debug(f"dense：{dense_obj}")
dense_list = [emb.tolist() for emb in dense_obj]
logger.debug(dense_list)
logger.debug("=" * 50)

# 稀疏向量获取：解析为字典格式（适配序列化/存储）
sparse_obj = embeddings["sparse"]
# 稀疏向量的csr_array存储方式
logger.debug(f"sparse：{sparse_obj}")
logger.debug(f"data = {sparse_obj.data.tolist()}")
logger.debug(f"indices = {sparse_obj.indices.tolist()}")
logger.debug(f"indptr = {sparse_obj.indptr.tolist()}")
processed_sparse = []
for i in range(len(texts)):
    # 提取第i个文本的稀疏向量索引：np.int64 → Python int（满足字典key可哈希要求）
    sparse_indices = sparse_obj.indices[sparse_obj.indptr[i]:sparse_obj.indptr[i + 1]].tolist()

    # 提取第i个文本的稀疏向量权重：np.float32 → Python float（适配JSON序列化/接口返回）
    sparse_data = sparse_obj.data[sparse_obj.indptr[i]:sparse_obj.indptr[i + 1]].tolist()

    # 构造{特征索引: 归一化权重}的稀疏向量字典
    # 把两个列表“打包”成一个字典（Milvus 数据库的要求）
    sparse_dict = {k: v for k, v in zip(sparse_indices, sparse_data)}
    processed_sparse.append(sparse_dict)
    logger.debug(f"第{i}个文本的稀疏向量：{sparse_dict}")

    # sparse_indices = [0, 5, 23, 156]    # 特征在词汇表中的位置编号
    # sparse_data = [0.8, 0.3, 0.9, 0.2]  # 每个特征的权重
    # zip 后生成：[(0, 0.8), (5, 0.3), (23, 0.9), (156, 0.2)]
    #              ↑   ↑
    #            索引 权重
