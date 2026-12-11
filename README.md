# 智能知识库问答系统

基于 Python 的 RAG 学习实践项目，支持文档导入、向量检索和大模型问答。本项目在尚硅谷相关课程学习实践的基础上整理；课程素材和第三方组件的权利归其各自权利人所有，使用和传播请遵循原始授权。

## 功能

- 文档导入：解析文档、切分文本，使用 BGE-M3 生成向量并写入 Milvus。
- 知识问答：基于问题检索知识库，结合 HyDE、结果融合和重排序生成回答。
- 使用 FastAPI 提供接口、LangGraph 组织流程，使用 SSE 返回问答进度和内容。
- MinIO 存储文件及图片，MongoDB 存储会话记录。

## 技术栈

Python、FastAPI、LangChain、LangGraph、Milvus、BGE-M3、MongoDB、MinIO。

## 运行准备

1. 准备 Python 环境和依赖：`pip install -e .`。BGE-M3 首次使用可能需要下载模型。
2. 准备 Milvus、MinIO、MongoDB 以及模型 API；将 `.env.example` 复制为 `.env`，填写自己的地址、账号和密钥。不要提交 `.env`。
3. Windows 下运行 `start-profile.bat`，选择本机或 VMware 模式；VMware 模式默认使用 `192.168.56.100`，请按实际环境调整，或运行 `python run_profile.py vm --host <虚拟机IP>`。
4. 文档导入页面为 `http://127.0.0.1:8000/import.html`，问答页面为 `http://127.0.0.1:8001/query.html`。停止服务可使用 `stop-profile.bat`。

本机及 VMware 模式都需要提前启动所依赖的服务；PDF、Word 解析还需要配置 MinerU。外部模型、解析和搜索服务可能产生费用。当前项目并未提供完整的自动化部署脚本，请按实际环境配置。

## 项目结构

`app/import_process`：文档导入；`app/query_process`：检索与问答；`app/clients`：数据库和对象存储；`prompts`：提示词；`test`：学习与调试脚本。

## 使用说明

本仓库为学习实践项目。公开演示前请检查数据授权、原始课程资料的使用条款及第三方服务配置，不要上传真实密钥、私人文件或运行日志。
