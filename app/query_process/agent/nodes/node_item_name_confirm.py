import json
from typing import Tuple, List, Dict, Any

from langchain_core.messages import SystemMessage, HumanMessage

from app.clients.milvus_utils import get_milvus_client, hybrid_search, create_hybrid_search_requests
from app.clients.mongo_history_utils import save_chat_message, update_message_item_names, get_recent_messages
from app.conf.milvus_config import milvus_config
from app.core.load_prompt import load_prompt
from app.core.logger import logger
from app.lm.embedding_utils import generate_embeddings
from app.lm.lm_utils import get_llm_client
from app.query_process.agent.node_base import NodeBase
from app.query_process.agent.state import QueryState


class NodeItemNameConfirm(NodeBase):
    """
    节点功能：确认用户问题中的核心商品名称。
    """

    # 覆盖基类的 name 属性，标识节点名称
    name: str = "node_item_name_confirm"

    def process(self, state: QueryState) -> QueryState:
        """
        必要参数：session_id、original_query
        更新参数：history、rewritten_query、item_names、answer
        :param state: 工作流状态对象
        :return: 更新后的状态对象
        """
        # 1. 入参校验
        session_id, original_query = self._step01_check_params(state)

        # 2. 查询历史记录并保存到state
        logger.info("2. 查询历史记录并保存到state")
        history = get_recent_messages(session_id)
        state["history"] = history
        logger.info(f"查询历史记录成功，共有{len(history)}条")

        # 商品识别阶段只参考最近2轮问答，避免历史中过长的答案把当前问题带偏
        # 完整历史仍保留在 state["history"] 中，供答案生成节点维持多轮对话
        recent_history_for_extract = history[-4:] if history else []

        # 3. 用户消息初步存储
        logger.info("3. 用户消息初步存储")
        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"用户消息初步存储成功，消息ID为【{message_id}】")

        # 4. 提取商品名称和生成改写问题（仅用最近1轮历史）
        item_names, rewritten_query = self._step04_extract_info(recent_history_for_extract, original_query)
        state["rewritten_query"] = rewritten_query

        # 5. 向量搜索：向量化后匹配商品名称
        query_results = self._step05_vectorize_and_query(item_names)

        # 6. 评分对齐：对商品名称进行分类
        align_results = self._step06_align_item_names(query_results)

        # 7. 根据结果构造answer从而决定流程走向
        if state.get("web_only"):
            # 联网问答模式：不因为没确认到商品而拒绝/反问，清空answer强制走检索流程
            # 此时本地向量检索结果为空，由联网搜索节点提供资料
            state["item_names"] = []
            state["answer"] = ""
            state["rewritten_query"] = rewritten_query or original_query
            logger.info("联网问答模式：跳过商品确认拦截，直接进入多路检索")
        else:
            self._step07_check_result(state, history, align_results)
            if not state.get("item_names"):
                # Non-product questions should search the whole knowledge base.
                state["answer"] = ""
                state["rewritten_query"] = rewritten_query or original_query

        # 8. 对初步存储的用户消息记录进行更新
        logger.info("8. 对初步存储的用户消息记录进行更新")
        save_chat_message(
            session_id=session_id,
            role="user",
            text=original_query,
            rewritten_query=rewritten_query,
            item_names=state.get("item_names") or [],
            message_id=message_id
        )
        logger.info(f"用户消息更新成功，消息ID为【{message_id}】")

        return state

    def _step01_check_params(self, state: QueryState) -> Tuple[str, str]:
        logger.info("1. 入参校验")

        session_id = state.get("session_id") or ""
        if not session_id:
            raise ValueError("核心参数【session_id】缺失")

        original_query = state.get("original_query") or "".strip()
        if not original_query:
            raise ValueError("核心参数original_query缺失")

        logger.info("参数校验通过")
        return session_id, original_query

    def _step04_extract_info(self, history: List[Dict[str, Any]], original_query: str) -> Tuple[List[str], str]:
        """
        利用LLM从当前问题以及历史会话中提取出主要询问的商品名称item_names（可多个，JSON列表形式）
        若商品名不够明确则返回空列表，同时根据上下文重新改写问题，保证问题独立完整
        :param history: 列表[字典] - 近期会话历史，每条消息含role/text等字段，格式：[{"role": "user/assistant", "text": "消息内容", "_id": "消息ID"}, ...]
        :param original_query: 字符串 - 用户当前原始查询问题（如："这个多少钱？"）
        :return: 字典 - 提取结果，固定包含2个字段，格式：
                 {
                     "item_names": ["商品名1", "商品名2", ...],  # 提取的商品名列表，无则空列表
                     "rewritten_query": "改写后的完整问题"       # 包含商品名的独立问题，无则返回原始query
                 }
        """
        logger.info("4. 提取商品名称和生成改写问题")
        item_names = []
        rewritten_query = original_query

        try:
            # （1）获取llm客户端
            llm_client = get_llm_client(json_mode=True)

            # （2）构造提示词
            # 构造历史消息提示词参数（每条截断到200字，避免长答案淹没当前问题）
            history_text = ""
            for history_msg in history:
                msg_text = str(history_msg.get('text') or '')
                if len(msg_text) > 200:
                    msg_text = msg_text[:200] + '...'
                history_text += f"{history_msg['role']}: {msg_text}\n"

            # 为了让Python把大括号当作 “普通字符” 保留下来，f-string 规定：用双大括号{{表示普通的左大括号，双大括号}}表示普通的右大括号
            prompt = load_prompt("rewritten_query_and_itemnames", history_text=history_text, query=original_query)

            # 构造LLM调用的消息列表，包含系统角色（定义助手身份）和用户角色（传入提示词）
            msg = [
                SystemMessage(content="你是一个专业的客服助手，擅长理解用户意图和提取关键信息。"),
                HumanMessage(content=prompt)
            ]

            # （4）调用llm
            resp = llm_client.invoke(msg)
            if not resp:
                logger.warning("LLM生成的商品名称和改写问题为空，将返回空商品名称和原用户问题")

            # （5）健壮性处理
            content = json.loads(resp.content)
            if "item_names" in content:
                item_names = content.get("item_names") or []
            if "rewritten_query" in content:
                rewritten_query = content.get("rewritten_query") or original_query

            logger.info(f"商品名称提取完成：{item_names}\n改写问题生成完成：{rewritten_query}")
            return item_names, rewritten_query
        except Exception as e:
            logger.warning(f"生成商品名称和改写问题失败，将返回空商品名称和原用户问题：\n{str(e)}")
            return item_names, rewritten_query

    def _step05_vectorize_and_query(self, item_names: List[str]) -> List[Dict[str, Any]]:
        """
        把分析出的item_names逐个向量化（BGEM3模型），并在Milvus向量数据库(knowledge_db_item_names)中执行混合搜索，获取匹配评分
        :param item_names: 列表[字符串] - 步骤4中 提取的商品名列表（如["苹果15", "华为P60"]）
        :return: 列表[字典] - 格式：
            [
                {
                    "extracted_name": "提取的原始商品名",  # 如"苹果15"
                    "matches": [                          # 该商品名的TopN匹配结果，无则空列表
                        {
                            "item_name": "数据库中的商品名",  # Milvus中存储的标准化商品名
                            "score": 0.98                  # 混合搜索的相似度评分（0-1，越高越相似）
                        },
                        ...
                    ]
                },
                ...
            ]
        """
        logger.info("5. 向量搜索：向量化后匹配商品名称")
        # 存储所有商品名的向量化+搜索结果列表
        query_results = []

        # （1）商品名称空值校验
        if len(item_names) <= 0:
            logger.warning("商品名为空，将返回空向量搜索结果")
            return query_results

        # （2）对所有商品名称批量生成BGE-M3向量（稠密+稀疏），相比逐个生成提升处理效率
        logger.info(f"正在为{len(item_names)}个商品名称生成向量，请稍候...")
        try:
            vectors = generate_embeddings(item_names)
        except Exception as e:
            logger.warning(f"向量生成失败，将返回空向量搜索结果：\n{str(e)}")
            return query_results
        logger.info(f"向量生成完成，开始执行向量搜索")

        # （3）获取Milvus客户端
        milvus_client = get_milvus_client()
        if not milvus_client:
            logger.warning("Milvus客户端获取失败，将返回空向量搜索结果")
            return query_results

        # 遍历每个商品名称，逐个执行向量搜索（保证结果与原始商品名一一对应）
        for i in range(len(item_names)):
            try:
                # （4）构建混合搜索请求
                hybrid_search_requests = create_hybrid_search_requests(
                    dense_vector=vectors.get("dense")[i],
                    sparse_vector=vectors.get("sparse")[i],
                    limit=5,
                )

                # （5）执行BGEM3混合向量搜索，获取数据库中的匹配结果和评分
                # 默认配置：稠/稀疏向量权重各0.8/0.2，开启评分归一化（将距离值转为0-1相似度评分）
                logger.info(f"正在执行向量搜索，商品名称：{item_names[i]}")
                hybrid_search_results = hybrid_search(
                    client=milvus_client,
                    collection_name=milvus_config.item_name_collection,
                    reqs=hybrid_search_requests,
                    ranker_weights=(0.8, 0.2),  # 稠/稀疏向量评分权重配比（和为1最佳）
                    norm_score=True,
                    limit=5,
                    output_fields=["item_name"],
                )

                # （6）若数据有效，则构建数据结构并添加到结果列表中
                if not hybrid_search_results:
                    logger.warning(f"向量搜索结果为空，将返回空向量搜索结果")
                    return query_results
                # 初始化当前商品名的匹配结果列表，存储匹配到的商品名+对应相似度评分
                matches = []
                if len(hybrid_search_results) > 0:
                    for hit in hybrid_search_results[0]:
                        matches.append({
                            "item_name": (hit.get("entity") or "").get("item_name") or "",
                            "score": hit.get("distance") or ""  # 0-1相似度评分
                        })
                query_results.append({
                    "extracted_name": item_names[i],  # 原始商品名称
                    "matches": matches  # 该商品名的Top5匹配结果（含评分）
                })

                logger.info(f"向量搜索完成，匹配到的商品名称和评分如下：{matches}")
            except Exception as e:
                logger.warning(f"商品名称为【{item_names[i]}】的向量搜索失败，跳过该商品名称，错误信息如下：\n{str(e)}")

        logger.info(f"向量搜索完成，共为{len(item_names)}个商品名称进行向量搜索")
        return query_results

    def _step06_align_item_names(self, query_results: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """
        根据Milvus搜索评分，逐个对齐step4提取的item_names，生成「确认商品名」和「候选商品名」
        对齐规则（优先级a>b>c>d）：
                a  如果只有一个匹配结果评分高于0.85 → 直接确认该商品名
                b  如果多条匹配结果评分超过0.85 → 优先取与原始提取名相同的，无则取分数最高的
                c  如果无0.85分以上结果 → 取分数≥0.6的最高前5个作为候选
                d  如果无0.6分及以上结果 → 不返回任何商品名（确认+候选均为空）
        :param query_results: 列表[字典] - step4的返回结果，每个商品名的搜索匹配数据（格式同step4返回值）
        :return: 字典 - 商品名对齐结果，包含确认列表和候选列表，格式：
                 {
                     "confirmed_item_names": ["确认商品名1", "确认商品名2"],  # 去重后的确认商品名，无则空列表
                     "options": ["候选商品名1", "候选商品名2", ...]          # 去重后的候选商品名，无则空列表
                 }
        """
        logger.info("6. 评分对齐：对商品名称进行分类")
        confirmed_item_names = []
        options = []

        # 向量搜索结果空值校验
        if not query_results:
            logger.warning("向量搜索结果为空，将返回空评分对齐结果")
            return {"confirmed_item_names": [], "options": []}

        # 针对向量数据库中匹配到的每个商品名称，执行评分对齐
        for query_result in query_results:
            extracted_name = query_result.get('extracted_name') or ""
            matches = query_result.get('matches') or []
            logger.info(f"正在对齐【{extracted_name}】商品名称")

            high_score_matches = [match for match in matches if (match.get("score") or 0) >= 0.85]
            # 规则a：只有一个高置信度结果（>0.85）→ 直接确认该商品名
            if len(high_score_matches) == 1:
                confirmed_item_name = high_score_matches[0].get("item_name")
                confirmed_item_names.append(confirmed_item_name)
                logger.info(f"【{extracted_name}】商品名称只有唯一高置信度匹配：【{confirmed_item_name}】")
                continue
            # 规则b：多个高置信度结果（>0.85）→ 优先取与原始提取名相同的，无则取分数最高的
            if len(high_score_matches) > 1:
                confirmed_item_name = ""
                for match in high_score_matches:
                    if match.get("item_name") == extracted_name:
                        confirmed_item_name = match.get("item_name")
                        logger.info(f"【{extracted_name}】商品名称有完全相同匹配：【{confirmed_item_name}】")
                        break
                if not confirmed_item_name:
                    confirmed_item_name = high_score_matches[0].get("item_name")
                    logger.info(f"【{extracted_name}】商品名称已取最高置信度匹配：【{confirmed_item_name}】")
                confirmed_item_names.append(confirmed_item_name)
                continue

            middle_score_matches = [match for match in matches if (match.get("score") or 0) >= 0.6]
            # 规则c: 无0.85分以上结果，取≥0.6分的最高前5个作为候选（只有确认列表为空才会到这）
            if len(middle_score_matches) > 0:
                options.extend([match.get("item_name") for match in middle_score_matches[:5]])
                logger.info(f"【{extracted_name}】商品名称匹配到5个候选商品名称：【{options}】")
                continue

            # 规则d: 无0.6分及以上结果 → 不做任何操作，确认+候选列表均为空
            logger.info(f"【{extracted_name}】商品名称无匹配结果")

        logger.info(f"对齐完成，确认列表中有{len(confirmed_item_names)}个商品名称，候选列表中有{len(options)}个商品名称")
        # 可能会提取出多个商品名称，然后进行向量搜索时会匹配到重复的商品名称，所以确认列表和候选列表均做去重处理
        return {
            "confirmed_item_names": list(set(confirmed_item_names)),
            "options": list(set(options))
        }

    def _step07_check_result(self, state: QueryState, history: List[Dict[str, Any]], align_result: Dict[str, List[str]]):
        """
        7 检查step6对齐后的商品名状态，分3种分支更新state，并同步更新历史消息的商品名关联
        :param state: 字典 - 原始会话状态，包含session_id/original_query等核心字段
        :param history: 列表[字典] - 近期会话历史
        :param align_result: 字典 - step6的对齐结果
        :return: 字典 - 更新后的会话状态，包含item_names/answer
        """
        logger.info("7. 根据结果构造answer从而决定流程走向")
        confirmed_item_names = align_result.get("confirmed_item_names") or []
        options = align_result.get("options") or []

        # 商品名称已确认
        if confirmed_item_names:
            # 更新历史记录：将已确认的商品名称关联到历史记录中
            update_ids = []
            for msg in history:
                msg["item_names"] = confirmed_item_names
                if msg.get("_id"):
                    update_ids.append(str(msg.get("_id")))
            update_message_item_names(update_ids, confirmed_item_names)
            # 同步更新state中的history
            state["history"] = history
            # 更新state
            state["item_names"] = confirmed_item_names
            # 若state中有answer则清空，后续会根据answer来决定流程走向
            if state.get("answer"):
                state["answer"] = ""
        # 只有候选商品名称
        elif options:
            # 更新state：此时还未确认商品名称，要让用户选择
            state["item_names"] = []
            # 构造answer：截取3个候选商品名称避免过长
            answer = f"您是想问以下哪个产品：{'、'.join(options[:3])}？请明确一下型号。"
            # 若state中有answer则清空，后续会根据answer来决定流程走向
            state["answer"] = answer
        # 没有匹配到合适的商品名称
        else:
            state["item_names"] = []
            state["answer"] = "抱歉，未找到相关产品，请提供准确型号以便我为您查询。"
        logger.info(f"answer已构建完成：{state.get('answer') or ''}")
