# 导入核心依赖：数据类、环境变量读取、路径处理
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# 提前加载.env配置文件（保持和原代码一致，只需执行一次）
load_dotenv()


@dataclass
class RerankerConfig:
    text_rerank_api_key: str
    text_rerank_model: str
    text_rerank_instruct: str
    text_rerank_base_url: str


# 实例化配置对象，和原代码lm_config风格保持一致
reranker_config = RerankerConfig(
    text_rerank_api_key=os.getenv("OPENAI_API_KEY"),
    text_rerank_model=os.getenv("TEXT_RERANK_MODEL"),
    text_rerank_instruct=os.getenv("TEXT_RERANK_INSTRUCT"),
    text_rerank_base_url=os.getenv("TEXT_RERANK_BASE_URL"),
)
