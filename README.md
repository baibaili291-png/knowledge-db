# 智能知识库问答系统

基于 **Python + RAG** 的知识库问答学习实践项目：将文档解析、切分并存入向量数据库，再根据用户问题检索相关内容，结合大模型生成回答。

项目分为**文档导入**和**检索问答**两个流程，使用 FastAPI 提供接口，LangGraph 编排流程，Milvus 保存向量，MinIO 保存文件，MongoDB 保存会话记录。

> 项目基于尚硅谷相关课程学习实践整理。课程素材和第三方组件的权利归各自权利人所有，使用与传播请遵循原始授权。

![智能知识库系统架构示意图](docs/images/architecture.svg)

## 项目能做什么

| 功能 | 实现方式 |
| --- | --- |
| 文档导入 | 上传 Markdown、PDF、DOC、DOCX；非 Markdown 文档使用 MinerU 解析 |
| 图片处理 | 处理 Markdown 中的图片，结合对象存储与视觉模型生成图片相关描述 |
| 知识库构建 | 文本切分、主体名称识别、BGE-M3 向量化和 Milvus 入库 |
| 知识检索 | 对问题进行改写和主体识别，通过向量检索、HyDE 等方式召回内容 |
| 结果处理 | 对检索结果进行 RRF 融合和重排序，筛选后交给大模型 |
| 对话交互 | FastAPI 提供接口，SSE 推送进度与回答，MongoDB 保存对话记录 |

> 部分功能需要配置外部服务、对应模型和密钥。具体效果取决于文档内容、模型、检索质量与服务状态。

## 使用示例

下面是一次用**虚构测试数据**跑通的 Markdown 导入与问答示例。图为流程示意，并非实际界面截图。

![文档入库和问答示意图](docs/images/demo-flow.svg)

1. 上传包含“测试台灯星光 A37 保修期限为 27 个月”的文档。
2. 导入流程依次完成文档切分、主体识别、向量生成与入库。
3. 输入“测试台灯星光 A37 的保修期限是多少个月？”。
4. 系统检索相关片段，生成回答：“保修期限是 27 个月。”

本示例仅说明一次测试结果，不代表模型在所有问题上都准确。PDF、DOC、DOCX 及图片处理需要按实际环境单独验证。

## 运行流程

### ① 文档导入

```text
上传文档 → 解析为 Markdown → 图片处理 → 文本切分
         → 主体名称识别 → BGE-M3 向量化 → Milvus 入库
```

文件可保存到 MinIO；流程由 LangGraph 节点组织，进度可通过任务状态接口查询。

### ② 检索问答

```text
输入问题 → 查询改写 / 主体识别 → 多路检索
         → RRF 融合 → 重排序 → 大模型生成回答 → 返回结果
```

项目包含原问题向量检索、HyDE 检索和网络搜索节点；不同模式与服务配置会影响实际执行路径。对话历史存放在 MongoDB，页面支持流式输出。

## 技术栈

| 类别 | 技术 | 用途 |
| --- | --- | --- |
| 编程与接口 | Python、FastAPI、Uvicorn | 后端逻辑、上传与问答接口 |
| 流程编排 | LangChain、LangGraph | 模型组件、节点与工作流 |
| 文档处理 | MinerU、文本分割器 | 文档解析和分块 |
| 向量与检索 | BGE-M3、Milvus、HyDE、RRF、Rerank | 向量化、召回、融合与排序 |
| 数据存储 | MinIO、MongoDB | 文件及图片、会话记录 |
| 页面交互 | HTML、CSS、JavaScript、SSE | 上传、问答与进度展示 |

## 本地运行

### 1. 准备环境

- Python **3.11 或更高版本**，以及可安装的项目依赖。
- 可访问的 Milvus、MinIO、MongoDB 服务。
- 可用的大模型 API；解析 PDF / Word 时需要 MinerU 服务。
- 可用的 BGE-M3 模型文件或模型下载网络。首次加载可能较慢，CPU 与内存占用取决于实际环境。

在项目目录中创建虚拟环境并安装依赖（Windows PowerShell）：

```powershell
git clone https://github.com/baibaili291-png/knowledge-db.git
cd knowledge-db
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

依赖安装可能受 Python 版本、操作系统和 PyTorch 环境影响；本项目并未在所有平台和 Python 版本上验证。

### 2. 配置服务

```powershell
Copy-Item .env.example .env
```

打开 `.env`，按自己的环境填写：

| 配置 | 作用 |
| --- | --- |
| `OPENAI_API_KEY`、`OPENAI_BASE_URL`、`LLM_DEFAULT_MODEL` | 对话模型连接 |
| `VLM_MODEL` | 图片理解模型 |
| `MINERU_API_TOKEN`、`MINERU_BASE_URL` | PDF / Word 文档解析 |
| `MILVUS_URL`、`MILVUS_USER`、`MILVUS_PASSWORD` | Milvus 连接；认证按实际服务配置 |
| `MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY` | 对象存储连接 |
| `MONGO_URL`、`MONGO_DB_NAME` | 对话记录存储 |
| `BGE_M3_PATH`、`BGE_DEVICE` | 向量模型位置和运行设备 |
| `MCP_API_KEY`、`MCP_DASHSCOPE_BASE_URL` | 网络搜索相关配置，按需启用 |

`.env` 含敏感信息，**不要上传到 GitHub 或发送给其他人**。外部模型、解析和搜索服务可能产生费用。

### 3. 启动项目

先启动并配置好数据库、存储及模型服务，然后在 Windows 上双击 `start-profile.bat`：

- 选择 **1**：连接 VMware 中的服务，默认地址为 `192.168.56.100`。
- 选择 **2**：使用 `.env` 中的本机服务地址。

如果虚拟机地址不同，可以指定：

```powershell
.\.venv\Scripts\python.exe run_profile.py vm --host <虚拟机IP>
```

导入页面：`http://127.0.0.1:8000/import.html`  
问答页面：`http://127.0.0.1:8001/query.html`  
接口文档：`http://127.0.0.1:8000/docs`、`http://127.0.0.1:8001/docs`

停止接口服务可双击 `stop-profile.bat`。切换模式前，请先停止当前接口服务。启动脚本**不会自动创建或启动**虚拟机及数据库服务。

## 接口速览

| 接口 | 方法 | 用途 |
| --- | --- | --- |
| `/upload` | POST | 上传文档并启动导入任务 |
| `/status/{task_id}` | GET | 查询文档导入进度 |
| `/query` | POST | 提交问题，支持普通或流式模式 |
| `/stream/{session_id}` | GET | 接收 SSE 进度与回答 |
| `/history/{session_id}` | GET | 查询指定会话历史 |
| `/health` | GET | 查询问答服务状态 |

完整请求参数以运行后的 FastAPI `/docs` 文档为准。

## 项目结构

```text
knowledge-db/
├── app/
│   ├── import_process/    # 文档导入接口与工作流
│   ├── query_process/     # 检索问答接口与工作流
│   ├── clients/           # Milvus、MinIO、MongoDB 客户端
│   ├── conf/              # 配置读取
│   ├── lm/                # 模型与向量化工具
│   └── utils/             # 状态、SSE 等工具
├── prompts/               # 提示词模板
├── test/                  # 学习与调试脚本
├── docs/images/           # 项目说明图
├── .env.example           # 环境变量示例，不含真实密钥
├── run_profile.py         # 本机 / 虚拟机模式启动
└── pyproject.toml         # 项目依赖
```

## 常见问题

**页面能打开，但上传或问答失败？** 检查 `.env` 中的地址及密钥，确认数据库、对象存储和模型服务可访问，再查看 `logs/` 中的日志。日志可能包含文档或问题内容，分享前请检查。

**虚拟机中的 MinIO 报时间偏差？** 检查虚拟机和宿主机的系统时间；两者相差过大会导致请求被拒绝。

**页面进度停在向量生成？** 较长文档会被分批处理，BGE-M3 首次加载和 CPU 推理可能较慢。可查看任务状态与日志，确认仍有新进度或是否报错。

**可以直接发布到公网吗？** 当前项目侧重本地学习与演示，未提供完整的公网部署、认证和权限隔离方案。公开前需要配置安全访问、数据权限、限流及资源成本控制。

## 来源说明

本仓库为课程学习实践项目。请勿上传真实密钥、个人文档或未经授权的资料；如需使用或传播课程素材，请先核对原始课程的授权条款。
