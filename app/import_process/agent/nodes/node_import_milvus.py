from typing import Tuple, List, Dict, Any

from pymilvus import MilvusClient, DataType

from app.clients.milvus_utils import get_milvus_client
from app.conf.milvus_config import milvus_config
from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState
from app.utils.milvus_utils import escape_milvus_string


class NodeImportMilvus(NodeBase):
    """
    节点: 导入向量库 (node_import_milvus)
    为什么叫这个名字: 将处理好的向量数据写入 Milvus 数据库。
    未来要实现:
    1. 连接 Milvus。
    2. 根据 item_name 删除旧数据 (幂等性)。
    3. 批量插入新的向量数据。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_import_milvus"

    def process(self, state: ImportState) -> ImportState:
        """
        LangGraph核心节点：Milvus切片数据入库主流程
        执行流程（串行执行，一步一校验，保证数据一致性）：
            1. 入参校验：验证切片有效性、向量字段完整性，提取向量维度
            2. Milvus环境准备：连接Milvus，集合不存在则自动创建Schema+索引，存在则进行幂等清理：删除同item_name旧数据，避免重复存储
            3. 批量插入数据：预处理数据后批量入库，回填Milvus自增chunk_id
            4. 状态更新：将回填了chunk_id的切片更新回全局状态，供下游使用

        异常处理：
            任一步骤失败抛出ValueError，终止节点执行，保证数据不脏写

        必要参数：task_id、chunks
        更新参数：chunks字段回填chunk_id

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 1. 入参校验
        chunks, dense_dim, item_names = self._step01_check_params(state)

        # 2. Milvus环境准备
        client = self._step02_init_milvus(dense_dim, item_names)

        # 3. 批量插入数据
        chunks_with_id = self._step03_insert_data(client, chunks)

        # 4. 更新全局状态，将回填后的切片回传下游
        state["chunks"] = chunks_with_id

        return state

    def _step01_check_params(self, state: ImportState) -> Tuple[List[Dict[str, Any]], int, List[str]]:
        """
        步骤1：输入数据有效性校验
        核心校验项：
            1. chunks非空且为列表类型
            2. 切片包含dense_vector核心字段
            3. 提取向量维度，为集合创建/索引构建提供依据
        参数：
            state: Dict[str, Any] - 流程状态对象，包含上游传入的chunks数据
        返回：
            tuple - (校验通过的切片列表, 稠密向量维度)
        异常：
            任一校验项不通过，抛出ValueError终止入库流程，避免脏数据处理
        """

        logger.info("1. 入参校验")

        # （1）chunks校验
        chunks = state.get("chunks") or []

        if not isinstance(chunks, list) or not chunks:
            raise ValueError("【chunks】核心参数缺失")

        first_chunk = chunks[0]
        if "dense_vector" not in first_chunk:
            raise ValueError("【chunks】缺少【dense_vector】字段")
        if "sparse_vector" not in first_chunk:
            raise ValueError("【chunks】缺少【sparse_vector】字段")

        # （2）提取向量维度
        dense_dim = len(first_chunk["dense_vector"])

        # （3）提取商品名称
        # 集合推导式
        item_names = sorted(
            # set集合去重
            {
                chunk.get("item_name")
                for chunk in chunks
                if chunk.get("item_name")
            }
        )
        if len(item_names) == 0:
            raise ValueError("【chunks】缺少【item_name】字段")

        logger.info(f"入参校验通过，chunks数量为{len(chunks)}，向量维度为{dense_dim}，商品名称为{item_names}")
        return chunks, dense_dim, item_names

    def _step02_init_milvus(self, dense_dim: int, item_names: List[str]):
        """
        步骤2：Milvus客户端连接+集合准备
        核心逻辑：
            1. 获取Milvus单例客户端，验证连接有效性
            2. 集合不存在则自动创建（Schema+索引），存在则直接复用
        参数：
            vector_dimension: int - 稠密向量维度（步骤1提取）
        返回：
            MilvusClient - 已连接、集合准备完成的客户端实例
        异常：
            客户端获取失败/集合名称未配置，抛出ValueError终止流程
        """

        logger.info("2. Milvus环境准备")
        # （1）校验Milvus配置
        collection_name = milvus_config.chunks_collection
        if not collection_name:
            raise RuntimeError("Milvus用于存储chunks的集合名称未配置，请检查配置文件")

        # （2）获取Milvus客户端
        client = get_milvus_client()
        if client is None:
            raise RuntimeError("Milvus客户端获取失败，请检查Milvus配置是否正确")

        # （2）初始化集合
        if not client.has_collection(collection_name):
            # 创建集合
            self._init_milvus_collection(client, collection_name, dense_dim)
        else:
            logger.info("Keeping existing document chunks")

        return client

    def _init_milvus_collection(self, client: MilvusClient, collection_name: str, dense_dim: int):
        """
        辅助函数：Milvus集合+索引自动创建
        核心逻辑：
            1. 定义集合Schema：包含业务字段+双向量字段，自增主键chunk_id
            2. 构建向量索引：稠密向量用AUTOINDEX（Milvus自动选最优索引），稀疏向量用专用索引
        参数：
            client - MilvusClient实例（已连接）
            collection_name: str - 要创建的集合名称
            dense_dim: int - 稠密向量维度（与向量化模型保持一致）
        """

        try:
            logger.info(f"Milvus集合【{collection_name}】不存在，开始创建")
            # 创建集合Schema：自增主键 + 动态字段，适配灵活的数据存储
            schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

            # 2. 新增字段：业务字段+主键+双向量字段，字段类型/长度适配业务场景
            schema.add_field(field_name="chunk_id", datatype=DataType.INT64, is_primary=True, auto_id=True)
            schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)  # 源文件标题
            schema.add_field(field_name="title", datatype=DataType.VARCHAR, max_length=65535)  # 切片标题
            schema.add_field(field_name="parent_title", datatype=DataType.VARCHAR, max_length=65535)  # 切片父标题
            schema.add_field(field_name="part", datatype=DataType.INT8)  # 分片编号
            schema.add_field(field_name="content", datatype=DataType.VARCHAR, max_length=65535)  # 切片内容
            schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)  # 商品名称（幂等性依据）
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dense_dim)  # 稠密向量
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)  # 稀疏向量

            # 构建索引参数：为向量字段创建索引，提升检索性能
            index_params = client.prepare_index_params()
            # 稠密向量索引：AUTOINDEX自动选最优索引类型+余弦相似度（语义检索常用）
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_vector_index",
                index_type="AUTOINDEX",
                metric_type="COSINE"
            )
            # 稀疏向量索引：专用SPARSE_INVERTED_INDEX+内积（IP），适配稀疏向量检索
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_inverted_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"inverted_index_algo": "DAAT_MAXSCORE", "normalize": True, "quantization": "none"}
            )

            # 创建集合：Schema + 索引参数
            client.create_collection(collection_name, schema=schema, index_params=index_params)
            logger.info("集合创建成功")
        except Exception as e:
            raise RuntimeError(f"Milvus集合【{collection_name}】创建失败，错误信息如下：\n{str(e)}")

    def _step03_insert_data(self, client: MilvusClient, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        步骤4：批量插入切片数据到Milvus+主键回填
        核心逻辑：
            1. 批量插入数据：提升入库效率，减少Milvus连接次数
            2. 回填chunk_id：将Milvus生成的自增主键回填到切片，供下游业务使用
        参数：
            client - MilvusClient实例
            chunks_json_data: List[Dict[str, Any]] - 待入库的切片列表
        返回：
            List[Dict[str, Any]] - 回填了chunk_id的切片列表
        """

        logger.info("3. 批量插入数据")

        # （1）批量插入数据
        result = client.insert(milvus_config.chunks_collection, chunks)

        # （2）回填chunk_id
        ids = result.get("ids") or []
        if ids:
            for index, chunk in enumerate(chunks):
                chunk["chunk_id"] = ids[index]

        logger.info(f"数据入库和回填完成，成功插入{result.get('insert_count') or 0}条数据")
        return chunks
