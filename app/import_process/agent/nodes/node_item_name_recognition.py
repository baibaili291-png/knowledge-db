import json
from pathlib import Path
from typing import Any, Tuple, List, Dict

from pymilvus import MilvusClient, DataType

from app.clients.milvus_utils import get_milvus_client
from app.conf.milvus_config import milvus_config
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.import_process.agent.node_base import NodeBase
from app.import_process.agent.state import ImportState
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.utils.milvus_utils import escape_milvus_string

"""
chunk结构说明：
    "file_title": 去后缀的MD文件名
    "title": chunk标题（无标题时命名为【无标题】，精切后命名为原标题-部分数）
    "parent_title": 父标题（默认文件名，精切后为原标题）
    "part": 部分数（0代表没有精切，其余数字代表精切后的第几部分）
    "content": chunk内容
    "item_name": 商品名称
"""

# --- 配置参数 (Configuration) # --- 配置参数 (Configuration) ---
# 大模型识别商品名称的上下文切片数：取前5个切片，避免上下文过长导致大模型输入超限
MAX_CHUNKS_NUM_OF_ITEM_NAME = 5
# 大模型上下文总字符数上限：适配主流大模型输入限制，默认2500
MAX_CONTEXT_CHARS = 2500


class NodeItemNameRecognition(NodeBase):
    """
    节点: 主体识别 (node_item_name_recognition)
    为什么叫这个名字: 识别文档核心描述的物品/商品名称 (Item Name)。
    未来要实现:
    1. 取文档前几段内容。
    2. 调用 LLM 识别这篇文档讲的是什么东西 (如: "Fluke 17B+ 万用表")。
    3. 存入 state["item_name"] 用于后续数据幂等性清理。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_recognition"

    def process(self, state: ImportState) -> ImportState:
        """
        LangGraph 核心节点：商品主体名称识别
        流程总览：
            1. 入参校验（文件标题+文本切片）
            2. 构建大模型识别主题词时所需的上下文
            3. 调用大模型识别商品名称
            4. 回填商品名称到state和chunks
            5. 生成商品名称的稠密/稀疏向量
            6. 将数据存入Milvus向量数据库

        必要参数：task_id、file_title、chunks
        更新参数：item_name

        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """

        # 1. 入参校验
        file_title, chunks, md_path = self._step01_check_params(state)

        # 2. 构建大模型识别主题词时所需的上下文
        context = self._step02_build_context(chunks)

        # 3. 调用大模型识别商品名称
        item_name = self._step03_call_llm(file_title, context)

        # 4. 回填商品名称到state和chunks并备份
        self._step04_update_item_name(item_name, state, chunks, md_path)

        # 5. 生成商品名称的稠密和稀疏向量
        dense_vector, sparse_vector = self._step05_generate_vectors(item_name)

        # 6. 将数据存入Milvus向量数据库
        self._step06_save_to_milvus(file_title, item_name, dense_vector, sparse_vector)

        return state

    def _step01_check_params(self, state: ImportState) -> Tuple[str, List[Dict[str, Any]], Path]:
        """
        步骤 1: 接收并校验流程输入
        核心作用：
            1. 从流程状态中提取文件标题、文本切片核心数据
            2. 做多层空值兜底，避免后续流程因空值报错
            3. 基础数据类型校验，保证下游流程输入有效性
        依赖的状态数据（上游节点产出）：
            - state["file_title"]: 上游提取的文件标题（优先使用）
            - state["chunks"]: 文本切片列表（每个切片为字典，含title/content等字段）
        返回值：
            Tuple[str, List[Dict]]: (处理后的文件标题, 校验后的文本切片列表)
        """

        logger.info("1. 入参校验")

        # （1）对file_title进行校验
        file_title = state.get("file_title") or ""
        if not file_title:
            raise ValueError("【file_title】核心参数缺失")

        # （2）对chunks进行校验
        chunks = state.get("chunks") or []
        if not isinstance(chunks, list) or not chunks:
            raise ValueError("【chunks】核心参数缺失")

        # （3）md_path校验
        md_path = state.get("md_path") or ""
        if not md_path:
            raise ValueError("【md_path】核心参数缺失")
        md_path = Path(md_path)

        logger.info("入参校验通过")
        return file_title, chunks, md_path

    def _step02_build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """
        步骤 2: 构建大模型识别主题词时所需的上下文
        核心作用：
            1. 限制切片数量：仅取前k个切片，避免上下文过长
            2. 限制字符长度：总上下文字符限制，适配大模型输入上限
            3. 格式化内容：带序号的结构化格式，提升大模型识别精度
        参数说明：
            chunks: 文本切片列表
        返回值：
            str: 格式化后的上下文字符串
        """

        logger.info("2. 构建大模型识别主题词时所需的上下文")

        # 存储格式化后的切片片段，保证上下文结构化
        context_chunks: List[str] = []
        # 统计已拼接字符数，用于控制总长度不超限
        context_chunks_chars = 0

        # 针对一定数量的chunk片段去构建上下文，避免超出大模型输入限制
        for index, chunk in enumerate(chunks[: MAX_CHUNKS_NUM_OF_ITEM_NAME]):
            chunk_title = chunk.get("title") or ""
            chunk_content = chunk.get("content") or ""

            piece = f"【切片{index}】\n标题：{chunk_title}\n内容：{chunk_content}"
            # 将需要加入大模型上下文的chunk放入列表
            context_chunks.append(piece)
            # 统计列表中的字符数
            context_chunks_chars += len(piece)
            # 若列表中的字符数已经超过限制，则停止添加
            if context_chunks_chars >= MAX_CONTEXT_CHARS:
                break

        # 将储存的chunk拼接成上下文供大模型识别整篇文章的主题词
        context = "\n\n".join(context_chunks)
        # 拼接完后再次对上下文进行截断，避免超出大模型输入限制
        if len(context) > MAX_CONTEXT_CHARS:
            context = context[: MAX_CONTEXT_CHARS]

        logger.info(f"上下文构建完成，字符数为{len(context)}")
        return context

    def _step03_call_llm(self, file_title: str, context: str):
        """
        步骤 3: 调用大模型实现商品名称/型号精准识别
        核心逻辑：
            1. 上下文为空 → 直接返回file_title（兜底，无需调用大模型）
            2. 上下文非空 → 加载标准化prompt模板，构建大模型对话消息
            3. 调用大模型后对返回结果做清洗，过滤无效字符
            4. 大模型返回空/调用异常 → 均返回file_title兜底，保证流程不中断
        核心特性：
            - 提示词解耦：通过load_prompt加载本地模板，无需硬编码
            - 格式兼容：兼容不同LLM客户端返回格式，防止属性报错
            - 异常兜底：全异常捕获，大模型服务不可用时不影响主流程
        参数：
            file_title: 处理后的文件标题（异常/空值时的兜底值）
            context: 步骤2构建的结构化切片上下文（大模型识别的核心依据）
        返回值：
            str: 清洗后的商品名称（异常/空值时返回原始file_title）
        """

        logger.info("3. 调用大模型识别商品名称")
        item_name = ""

        # 大模型上下文校验
        if not context:
            logger.info("用于大模型提取商品名称的上下文为空，将返回文件名作为商品名称进行兜底")
            return file_title

        try:
            # 创建大模型客户端对象
            llm = get_llm_client()
            if not llm:
                logger.exception("未找到可用的LLM客户端，将返回文件名作为商品名称进行兜底")
                return file_title

            # 加载大模型提示词并进行调用
            msg = load_prompt("item_name_recognition_new", file_title=file_title, context=context)
            resp = llm.invoke(msg)

            # 适配不同大模型的返回结果
            content_keys = ["content", "text", "message", "response"]
            for key in content_keys:
                item_name = getattr(resp, key, file_title)
                if item_name != file_title:
                    break

            # 清洗商品名称，过滤空格、换行、回车、制表符等无效字符
            item_name = item_name.replace(" ", "").replace("\n", "").replace("\r", "").replace("\t", "")
        except Exception as e:
            logger.exception(f"大模型调用异常，将返回文件名作为商品名称进行兜底，异常信息如下：\n{str(e)}")
            return file_title

        logger.info(f"商品名称识别完成，识别结果为：{item_name}")
        return item_name

    def _step04_update_item_name(self, item_name: str, state: ImportState, chunks: List[Dict[str, Any]], md_path: Path):
        """
        步骤 4: 回填商品名称到state和chunks并备份
        核心作用：
            1. 全局状态更新：将item_name存入state，供下游所有节点直接使用
            2. 切片数据补全：为每个切片添加item_name字段，保证数据一致性
            3. 状态同步：更新state中的chunks，确保切片修改全局生效
        设计思路：
            所有切片关联同一商品名称，保证后续向量入库、检索时的维度一致性
        参数：
            state: 流程状态对象（ImportGraphState），全局数据载体
            chunks: 校验后的文本切片列表（步骤1输出）
            item_name: 步骤3识别并清洗后的商品名称
        """

        logger.info("4. 回填商品名称到state和chunks并备份")
        # （1）将item_name回填到所有chunks中
        for chunk in chunks:
            chunk["item_name"] = item_name
        logger.info(f"商品名称【{item_name}】回填完成，共回填了{len(chunks)}个chunk")

        # （2）更新state
        state["item_name"] = item_name
        state["chunks"] = chunks
        logger.info("state状态更新完成")

        # （3）备份chunks
        try:
            chunks_path = md_path.parent / "chunks_with_item_name.json"
            chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=4), encoding="utf-8")
            logger.info(f"携带商品名称的chunks结果已备份至：{str(chunks_path)}")
        except Exception as e:
            logger.exception(f"chunks结果备份失败，但不影响节点运行，错误信息如下：\n{str(e)}")

    def _step05_generate_vectors(self, item_name) -> Tuple[List, Dict]:
        """
        步骤 5: 为商品名称生成BGE-M3稠密+稀疏双向量（Milvus向量检索核心）
        核心说明：
            - 稠密向量（dense_vector）：BGE-M3固定1024维，记录文本深层语义信息
            - 稀疏向量（sparse_vector）：变长键值对，记录文本商品名称/特征位置信息
        依赖工具：
            generate_embeddings：封装BGE-M3模型，批量生成双向量，兼容单条/批量输入
        参数：
            item_name: 步骤3识别的商品名称（非空，空值时直接返回空向量）
        返回值：
            Tuple[Any, Any]: (稠密向量列表, 稀疏向量字典)
        """

        logger.info("5. 生成商品名称的稠密和稀疏向量")
        # 校验商品名称
        if not item_name:
            raise ValueError("商品名称为空，无法生成向量")

        # 生成稠密向量和稀疏向量
        try:
            vector_result = generate_embeddings([item_name])
        except Exception:
            raise

        # 结果校验
        if vector_result and "dense" in vector_result and "sparse" in vector_result:
            dense_vector = vector_result["dense"][0]
            sparse_vector = vector_result["sparse"][0]
            logger.info(f"【{item_name}】商品名称向量化成功\n稠密向量为：{dense_vector[: 5]}...\n稀疏向量为：{sparse_vector}")
            return dense_vector, sparse_vector
        else:
            raise RuntimeError(f"【{item_name}】商品名称向量化失败")

    def _step06_save_to_milvus(self, file_title: str, item_name: str, dense_vector: List, sparse_vector: Dict):
        """
        步骤 6: 将商品名称、文件标题、双向量持久化到 Milvus 向量数据库
        核心逻辑：
            1. 配置校验：检查 Milvus 连接地址和集合名配置，缺失则跳过
            2. 客户端获取：获取单例 Milvus 客户端，连接失败则跳过
            3. 集合初始化：无集合则创建（定义 Schema+索引），有集合则直接使用（幂等性处理：删除同名商品数据，避免重复存储）
            4. 插入数据：构造符合 Schema 的数据，非空向量才添加
            5. 加载集合：插入后强制加载集合，确保数据立即可查/Attu可见
        索引设计：
            - 稠密向量：IVF_FLAT 索引 + 余弦相似度（COSINE），兼容性好，适合小数据量
            - 稀疏向量：SPARSE_INVERTED_INDEX 索引 + 内积（IP），稀疏向量专用，检索效率高
        参数：
            file_title: 处理后的文件标题
            item_name: 识别后的商品名称（主键去重依据）
            dense_vector: 步骤 5 生成的稠密向量（1024 维列表）
            sparse_vector: 步骤 5 生成的稀疏向量（字典格式）
        """

        logger.info("6. 将数据存入Milvus向量数据库")
        # （1）校验Milvus配置
        logger.info("（1）校验Milvus配置")
        if not milvus_config.milvus_url:
            raise RuntimeError("Milvus连接地址未配置，请检查配置文件")

        collection_name = milvus_config.item_name_collection
        if not collection_name:
            raise RuntimeError("Milvus用于存储商品名称的集合名称未配置，请检查配置文件")

        if not milvus_config.milvus_user:
            raise RuntimeError("Milvus用户名未配置，请检查配置文件")

        if not milvus_config.milvus_password:
            raise RuntimeError("Milvus密码未配置，请检查配置文件")
        logger.info("Milvus配置校验通过")

        # （2）获取Milvus客户端
        logger.info("（2）获取Milvus客户端")
        client = get_milvus_client()
        if client is None:
            raise RuntimeError("Milvus客户端获取失败，请检查Milvus配置是否正确")
        logger.info("Milvus客户端获取成功")

        # （3）集合初始化
        if not client.has_collection(collection_name):
            # 创建集合
            self._init_milvus_collection(client, collection_name, len(dense_vector))
        else:
            matches = client.query(collection_name, filter=f'item_name=="{escape_milvus_string(item_name)}"',
                                   output_fields=["item_name"], limit=1)
            if matches:
                logger.info("Reusing existing item name")
                return

        data = {
            "file_title": file_title,
            "item_name": item_name,
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector
        }
        # 将组装好的数据插入到Milvus中
        client.insert(collection_name, data)
        logger.info("数据插入成功")

        # （5）加载集合
        logger.info("（5）加载集合")
        # 预加载集合到内存，提升删除和后续插入的性能
        # 把 Milvus 集合想象成一本书：
        #     未加载状态 = 书在书架上（节省内存，但无法快速查阅）
        #     已加载状态 = 书在桌面上（占用内存，可以随时翻阅）
        # 适合高频查询的生产环境
        client.load_collection(collection_name)
        logger.info("集合加载成功")

    def _init_milvus_collection(self, client: MilvusClient, collection_name: str, dense_dim: int):
        """初始化Milvus集合"""

        logger.info("（3）初始化Milvus中用于存储商品名称的集合")
        try:
            logger.info(f"Milvus集合【{collection_name}】不存在，开始创建")
            # 创建集合Schema：自增主键 + 动态字段，适配灵活的数据存储
            schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

            # 添加自增主键字段：INT64类型，唯一标识每条数据
            schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True, auto_id=True)
            # 添加文件标题字段：VARCHAR类型，最大长度65535，适配长标题
            schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=65535)
            # 添加设备名字段：VARCHAR类型，最大长度65535，去重依据
            schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段：FLOAT_VECTOR，1024维（BGE-M3固定维度）
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dense_dim)
            # 添加稀疏向量字段：SPARSE_FLOAT_VECTOR，变长
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

            # 构建索引参数：为向量字段创建索引，提升检索性能
            index_params = client.prepare_index_params()
            # 稠密向量索引：IVF_FLAT + COSINE，nlist=128（聚类数，平衡精度和速度）
            # 与其他索引对比（速览）
            """
              索引	        精度          速度	        适用规模
              FLAT	        100%          最慢	        ≤10 万
              IVF_FLAT      高（≈98%）     中            10 万–1000 万
              IVF_PQ	    中（≈90%）     快 	        千万–亿级
              HNSW	        高	          最快	        全规模
            """
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_vector_index",
                # IVF_FLAT（Inverted File with Flat） 是向量数据库中最常用的高精度、中等速度的近似最近邻（ANN）索引算法，核心是 “先聚类分桶、再桶内暴力精确检索”。
                index_type="IVF_FLAT",
                #  COSINE（余弦相似度） 文本语义检索中，不同长度的句子（如 “苹果手机” 和 “我想买苹果手机”）的向量长度不同，但方向一致，用余弦能精准匹配语义，忽略长度差异。
                metric_type="COSINE",
                # nlist：聚类数（桶数），通常设为 4×√N（N为向量总数）
                params={"nlist": 128}
            )
            # 稀疏向量索引
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_vector_index",
                # 稀疏倒排索引 专门为稀疏向量（比如文本的 TF-IDF 向量、商品名称权重向量，
                # 特点是大部分元素为 0，只有少数维度有值，是稀疏向量检索的标配索引类型。
                index_type="SPARSE_INVERTED_INDEX",
                # IP（内积，Inner Product）如果向量是 “文本语义向量 + 商品名称权重”，长度代表文本与主题的关联强度，
                # 此时用 IP 能同时体现 “语义匹配度” 和 “关联强度”。
                metric_type="IP",
                params={
                    "inverted_index_algo": "DAAT_MAXSCORE",
                    # ↑ 使用 DAAT_MAXSCORE 算法（Dynamic And-And Threshold）
                    #   高效的稀疏检索算法，类似搜索引擎的倒排索引
                    "normalize": True,
                    # ↑ L2 归一化，让内积 (IP) 等价于余弦相似度
                    #   结果范围在 0-1 之间，便于理解
                    "quantization": "none"
                    # ↑ 关闭量化，保持原始精度：模型生成的向量已经压缩的一半的精度了（BGE_FP16=1），这里就不再压缩了
                    # "quantization": "none" → 存储原始向量，不压缩
                    # "quantization": "sq8" → 存储压缩后的向量（8-bit 量化）
                }
            )

            # 创建集合：Schema + 索引参数
            client.create_collection(collection_name, schema=schema, index_params=index_params)
            logger.info("集合创建成功")
        except Exception as e:
            raise RuntimeError(f"Milvus集合【{collection_name}】初始化失败，错误信息如下：\n{str(e)}")
