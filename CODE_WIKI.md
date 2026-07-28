# 掌柜智库 (SGG_KB_RAG) — Code Wiki

## 目录

1. [项目概述](#1-项目概述)
2. [项目目录结构](#2-项目目录结构)
3. [系统架构](#3-系统架构)
4. [核心流水线](#4-核心流水线)
   - [4.1 知识库构建流水线 (Import)](#41-知识库构建流水线-import)
   - [4.2 智能检索流水线 (Query)](#42-智能检索流水线-query)
5. [模块详解](#5-模块详解)
   - [5.1 配置层 (`app/conf/`)](#51-配置层-appconf)
   - [5.2 核心层 (`app/core/`)](#52-核心层-appcore)
   - [5.3 客户端层 (`app/clients/`)](#53-客户端层-appclients)
   - [5.4 模型层 (`app/lm/`)](#54-模型层-applm)
   - [5.5 导入流程 (`app/import_process/`)](#55-导入流程-appimport_process)
   - [5.6 查询流程 (`app/query_process/`)](#56-查询流程-appquery_process)
   - [5.7 工具层 (`app/utils/`)](#57-工具层-apputils)
   - [5.8 MCP 模块 (`app/mcp/`)](#58-mcp-模块-appmcp)
   - [5.9 SSE 模块 (`app/sse/`)](#59-sse-模块-appsse)
   - [5.10 测试模块 (`test/`)](#510-测试模块-test)
6. [关键数据结构](#6-关键数据结构)
   - [6.1 ImportGraphState](#61-importgraphstate)
   - [6.2 QueryGraphState](#62-querygraphstate)
   - [6.3 Milvus 向量数据库 Schema](#63-milvus-向量数据库-schema)
7. [依赖关系](#7-依赖关系)
8. [项目运行方式](#8-项目运行方式)
9. [配置说明](#9-配置说明)

---

## 1. 项目概述

**掌柜智库** 是一套基于 **RAG（Retrieval-Augmented Generation，检索增强生成）** 架构构建的 **企业级私有知识库智能问答系统**。代码规模约 5500+ 行，具备完整生产级可用度。

### 核心定位

全链路、高鲁棒性、可扩展的企业级智能问答系统，支持：

- 私有知识安全管理与私有化部署
- 多格式文档（PDF/Markdown）自动解析与结构化入库
- 多路召回、混合向量检索、重排序、联网搜索补充
- SSE 流式输出，实时交互体验
- 多轮对话历史管理

### 技术栈

| 层级 | 技术 |
|------|------|
| 工作流编排 | **LangGraph** + LangChain 生态 |
| 深度学习框架 | **PyTorch** |
| 嵌入模型 | **BGE-M3** (FlagEmbedding) |
| 重排序模型 | **BGE-Reranker** (FlagEmbedding) |
| 大语言模型 | **通义千问 (Qwen)** 系列 |
| 向量数据库 | **Milvus** |
| 对象存储 | **MinIO** |
| 历史记录 | **MongoDB** |
| PDF 解析 | **MinerU** |
| Web 框架 | **FastAPI** + Uvicorn |
| 日志 | **Loguru** |
| 依赖管理 | **uv** |

---

## 2. 项目目录结构

```
/workspace/
├── app/                          # 应用主目录
│   ├── clients/                  # 外部服务客户端
│   │   ├── milvus_utils.py       # Milvus 向量数据库客户端
│   │   ├── minio_utils.py        # MinIO 对象存储客户端
│   │   ├── minio_utils_new.py    # MinIO 客户端（新版）
│   │   ├── mongo_history_utils.py       # MongoDB 历史对话客户端
│   │   └── mongo_history_utils_new.py   # MongoDB 客户端（新版）
│   ├── conf/                     # 配置模块
│   │   ├── embedding_config.py   # BGE-M3 嵌入模型配置
│   │   ├── lm_config.py          # 大语言模型配置
│   │   ├── milvus_config.py      # Milvus 向量库配置
│   │   ├── mineru_config.py      # MinerU PDF 解析配置
│   │   ├── minio_config.py       # MinIO 对象存储配置
│   │   ├── reranker_config.py    # 重排序模型配置
│   │   └── bailian_mcp_config.py # 百炼 MCP 联网搜索配置
│   ├── core/                     # 核心工具
│   │   ├── logger.py             # 日志系统（日志装饰器）
│   │   └── load_prompt.py        # 提示词模板加载器
│   ├── import_process/           # 知识库导入流程
│   │   ├── agent/
│   │   │   ├── main_graph.py     # LangGraph 导入主图
│   │   │   ├── state.py          # 导入流程状态定义
│   │   │   └── nodes/            # 7 个导入节点
│   │   │       ├── node_entry.py                   # 节点1：入口分发
│   │   │       ├── node_pdf_to_md.py               # 节点2：PDF→Markdown
│   │   │       ├── node_md_img.py                  # 节点3：图片处理
│   │   │       ├── node_document_split.py           # 节点4：文档切片
│   │   │       ├── node_item_name_recognition.py    # 节点5：主体识别
│   │   │       ├── node_bge_embedding.py            # 节点6：向量化
│   │   │       └── node_import_milvus.py            # 节点7：Milvus 入库
│   │   ├── api/
│   │   │   └── server.py        # 导入服务 FastAPI 接口
│   │   └── page/
│   │       └── import.html       # 导入页面
│   ├── query_process/            # 智能检索流程
│   │   ├── agent/
│   │   │   ├── main_graph.py     # LangGraph 查询主图
│   │   │   ├── state.py          # 查询流程状态定义
│   │   │   └── nodes/            # 7 个查询节点
│   │   │       ├── node_item_name_confirm.py      # 节点1：意图识别
│   │   │       ├── node_search_embedding.py        # 节点2：向量检索
│   │   │       ├── node_search_embedding_hyde.py   # 节点3：HyDE 检索
│   │   │       ├── node_web_search_mcp.py          # 节点4：联网搜索
│   │   │       ├── node_rrf.py                     # 节点5：RRF 融合
│   │   │       ├── node_rerank.py                  # 节点6：重排序
│   │   │       └── node_answer_output.py           # 节点7：答案生成
│   │   ├── api/
│   │   │   └── server.py        # 查询服务 FastAPI 接口
│   │   └── page/
│   │       └── chat.html         # 对话页面
│   ├── lm/                       # 模型调用层
│   │   ├── lm_utils.py           # LLM 客户端（ChatOpenAI 封装）
│   │   ├── embedding_utils.py    # BGE-M3 嵌入向量生成
│   │   └── reranker_utils.py     # BGE-Reranker 重排序
│   ├── mcp/                      # MCP 协议示例
│   ├── sse/                      # SSE 学习示例
│   ├── tool/                     # 模型下载工具
│   └── utils/                    # 通用工具
│       ├── path_util.py          # 路径工具
│       ├── task_utils.py         # 任务追踪（内存态）
│       ├── sse_utils.py          # SSE 流式推送
│       ├── rate_limit_utils.py   # API 速率限制
│       ├── escape_milvus_string_utils.py  # Milvus 字符串转义
│       ├── normalize_sparse_vector.py     # 稀疏向量归一化
│       └── format_utils.py       # JSON 格式化
├── prompts/                      # 提示词模板 (*.prompt)
├── doc/                          # 测试文档（PDF）
├── output/                       # 输出目录
├── test/                         # 测试脚本
├── 笔记/                         # 项目文档笔记
└── 细节记录/                     # 开发日志
```

---

## 3. 系统架构

### 整体架构图

系统采用 **双流水线 + 分层架构** 设计：

```
┌──────────────────────────────────────────────────────────────────┐
│                        前端页面 (HTML)                            │
│              import.html（导入）  /  chat.html（对话）             │
└───────────────────────┬──────────────────┬───────────────────────┘
                        │                  │
              ┌─────────▼──────┐  ┌────────▼──────────┐
              │ FastAPI :8000  │  │ FastAPI :8001      │
              │  Import API    │  │  Query API         │
              └─────────┬──────┘  └────────┬──────────┘
                        │                  │
              ┌─────────▼──────┐  ┌────────▼──────────┐
              │  LangGraph     │  │  LangGraph         │
              │  Import Graph  │  │  Query Graph       │
              │  (7个节点)     │  │  (7个节点)         │
              └─────────┬──────┘  └────────┬──────────┘
                        │                  │
    ┌───────────────────┼──────────────────┼───────────────────────┐
    │                   │    服务层         │                       │
    │  ┌────────┐  ┌────▼─────┐  ┌────────▼──────┐  ┌──────────┐  │
    │  │ MinerU │  │  Milvus  │  │     MinIO     │  │ MongoDB  │  │
    │  │PDF解析 │  │ 向量数据库│  │  对象存储     │  │ 历史记录 │  │
    │  └────────┘  └──────────┘  └───────────────┘  └──────────┘  │
    │  ┌────────┐  ┌──────────┐  ┌───────────────┐                 │
    │  │  LLM   │  │BGE-M3    │  │ BGE-Reranker  │                 │
    │  │(Qwen)  │  │Embedding │  │ 重排序模型    │                 │
    │  └────────┘  └──────────┘  └───────────────┘                 │
    └──────────────────────────────────────────────────────────────┘
```

### 分层架构

| 层级 | 目录 | 职责 |
|------|------|------|
| **API 层** | `app/*/api/` | FastAPI 接口，处理 HTTP 请求/响应 |
| **编排层** | `app/*/agent/` | LangGraph 状态图，编排节点执行流程 |
| **节点层** | `app/*/agent/nodes/` | 业务逻辑节点，每个节点完成一个独立任务 |
| **模型层** | `app/lm/` | LLM/Embedding/Reranker 模型调用封装 |
| **客户端层** | `app/clients/` | 外部服务（Milvus/MinIO/MongoDB）连接管理 |
| **配置层** | `app/conf/` | 环境变量驱动的配置管理 |
| **工具层** | `app/utils/` | 通用工具函数 |

---

## 4. 核心流水线

### 4.1 知识库构建流水线 (Import)

**入口**: `app/import_process/agent/main_graph.py` → `kb_import_app`

**流程**: 原始文档 → 结构化解析 → 图片理解 → 语义切片 → 主体识别 → 向量化 → 向量库入库

```
START → node_entry → node_pdf_to_md → node_md_img → node_document_split
       → node_item_name_recognition → node_bge_embedding → node_import_milvus → END
```

| 节点 | 文件 | 核心功能 |
|------|------|----------|
| **node_entry** | [node_entry.py](file:///workspace/app/import_process/agent/nodes/node_entry.py) | 入口分发：根据文件类型(.pdf/.md)决定路由 |
| **node_pdf_to_md** | [node_pdf_to_md.py](file:///workspace/app/import_process/agent/nodes/node_pdf_to_md.py) | 调用 MinerU API 将 PDF 转为 Markdown，下载并解压结果 |
| **node_md_img** | [node_md_img.py](file:///workspace/app/import_process/agent/nodes/node_md_img.py) | 多模态图片理解：VLM 分析图片→上传 MinIO→替换 MD 中图片链接 |
| **node_document_split** | [node_document_split.py](file:///workspace/app/import_process/agent/nodes/node_document_split.py) | 语义驱动切片：按标题层级切分，超长块二次切分，保留上下文 |
| **node_item_name_recognition** | [node_item_name_recognition.py](file:///workspace/app/import_process/agent/nodes/node_item_name_recognition.py) | LLM 识别文档主体名称，存入 Milvus 文档级索引 |
| **node_bge_embedding** | [node_bge_embedding.py](file:///workspace/app/import_process/agent/nodes/node_bge_embedding.py) | BGE-M3 生成稠密+稀疏向量，批量处理 |
| **node_import_milvus** | [node_import_milvus.py](file:///workspace/app/import_process/agent/nodes/node_import_milvus.py) | 创建 Collection，删除旧数据，插入新切片数据 |

### 4.2 智能检索流水线 (Query)

**入口**: `app/query_process/agent/main_graph.py` → `query_app`

**流程**: 用户提问 → 意图识别 → 多路召回 → 结果融合 → 重排序 → LLM 生成答案 → SSE 流式输出

```
START → node_item_name_confirm → ┬→ node_search_embedding ──┐
                                  ├→ node_search_embedding_hyde ─┤
                                  └→ node_web_search_mcp ────────┘
                                         ↓
                                    node_rrf (RRF 融合)
                                         ↓
                                    node_rerank (重排序)
                                         ↓
                                    node_answer_output (答案生成)
                                         ↓
                                        END
```

| 节点 | 文件 | 核心功能 |
|------|------|----------|
| **node_item_name_confirm** | [node_item_name_confirm.py](file:///workspace/app/query_process/agent/nodes/node_item_name_confirm.py) | 意图识别：LLM 提取商品名+问题改写，向量库确认主体 |
| **node_search_embedding** | [node_search_embedding.py](file:///workspace/app/query_process/agent/nodes/node_search_embedding.py) | 向量检索：rewritten_query 向量化→Milvus 混合检索 |
| **node_search_embedding_hyde** | [node_search_embedding_hyde.py](file:///workspace/app/query_process/agent/nodes/node_search_embedding_hyde.py) | HyDE 检索：LLM 生成假设答案→向量化→检索 |
| **node_web_search_mcp** | [node_web_search_mcp.py](file:///workspace/app/query_process/agent/nodes/node_web_search_mcp.py) | 联网搜索：通过 MCP 协议调用百炼 WebSearch API |
| **node_rrf** | [node_rrf.py](file:///workspace/app/query_process/agent/nodes/node_rrf.py) | RRF 融合：倒数秩融合，加权合并多路召回结果 |
| **node_rerank** | [node_rerank.py](file:///workspace/app/query_process/agent/nodes/node_rerank.py) | 重排序：BGE-Reranker Cross-Encoder 精排，动态断崖截断 |
| **node_answer_output** | [node_answer_output.py](file:///workspace/app/query_process/agent/nodes/node_answer_output.py) | 答案生成：构建 Prompt→LLM 生成→SSE 流式推送→写 MongoDB |

---

## 5. 模块详解

### 5.1 配置层 (`app/conf/`)

所有配置类使用 `@dataclass` 定义，通过 `python-dotenv` 从 `.env` 文件加载环境变量。

| 配置类 | 文件 | 关键字段 |
|--------|------|----------|
| **EmbeddingConfig** | [embedding_config.py](file:///workspace/app/conf/embedding_config.py) | `bge_m3_path`, `bge_device`, `bge_fp16` |
| **LLMConfig** | [lm_config.py](file:///workspace/app/conf/lm_config.py) | `base_url`, `api_key`, `lv_model`, `llm_model`, `llm_temperature` |
| **MilvusConfig** | [milvus_config.py](file:///workspace/app/conf/milvus_config.py) | `milvus_url`, `chunks_collection`, `item_name_collection` |
| **MinIOConfig** | [minio_config.py](file:///workspace/app/conf/minio_config.py) | `endpoint`, `access_key`, `secret_key`, `bucket_name`, `minio_secure` |
| **MineruConfig** | [mineru_config.py](file:///workspace/app/conf/mineru_config.py) | `base_url`, `api_key` |
| **RerankerConfig** | [reranker_config.py](file:///workspace/app/conf/reranker_config.py) | `bge_reranker_large`, `bge_reranker_device`, `bge_reranker_fp16` |
| **McpConfig** | [bailian_mcp_config.py](file:///workspace/app/conf/bailian_mcp_config.py) | `mcp_base_url`, `api_key` |

### 5.2 核心层 (`app/core/`)

#### logger.py — 日志系统

- 基于 **Loguru**，支持 `.env` 配置控制台/文件双输出
- 自动生成 `logs/app_YYYYMMDD.log`，按天切割，自动清理
- 提供 `@node_log` 和 `@step_log` 装饰器，自动记录节点/步骤的耗时和追踪 ID
- 通过 `fix_log_position` 穿透调用栈，精确定位业务代码调用位置

**关键函数**:

| 函数 | 说明 |
|------|------|
| `init_logger()` | 初始化日志配置，移除默认 handler，添加控制台/文件输出 |
| `node_log(node_name)` | 装饰器工厂：自动记录节点开始/完成/异常，含耗时 |
| `step_log(step_name)` | 装饰器工厂：自动记录步骤开始/完成/异常 |

#### load_prompt.py — 提示词加载器

- 从 `prompts/` 目录加载 `.prompt` 模板文件
- 支持 Python `str.format()` 风格的变量占位符渲染

**关键函数**:

| 函数 | 说明 |
|------|------|
| `load_prompt(name, **kwargs)` | 加载模板并渲染变量，返回最终 Prompt 字符串 |

### 5.3 客户端层 (`app/clients/`)

#### milvus_utils.py — Milvus 向量数据库客户端

基于 `pymilvus` 的 **MilvusClient**，提供单例连接管理。

**关键函数**:

| 函数 | 说明 |
|------|------|
| `get_milvus_client()` | 单例模式获取 MilvusClient 实例 |
| `fetch_chunks_by_chunk_ids(client, collection_name, chunk_ids)` | 按主键批量查询切片数据 |
| `create_hybrid_search_requests(dense_vector, sparse_vector)` | 创建稠密+稀疏混合搜索请求 |
| `hybrid_search(client, collection_name, reqs)` | 执行混合搜索，使用 WeightedRanker 融合结果 |

#### minio_utils.py — MinIO 对象存储客户端

基于 `minio` SDK，提供单例连接管理，自动创建桶并设置公开读策略。

**关键函数**:

| 函数 | 说明 |
|------|------|
| `get_minio_client()` | 懒加载单例获取 MinIO 客户端，自动初始化桶 |

#### mongo_history_utils.py — MongoDB 历史对话客户端

基于 `pymongo`，封装对话记录的 CRUD 操作。

**关键函数**:

| 函数 | 说明 |
|------|------|
| `get_history_mongo_tool()` | 单例模式获取 HistoryMongoTool 实例 |
| `save_chat_message(session_id, role, text)` | 新增/更新对话记录 |
| `get_recent_messages(session_id, limit)` | 查询最近 N 条对话记录 |
| `clear_history(session_id)` | 清空指定会话的对话记录 |
| `update_message_item_names(ids, item_names)` | 批量更新关联商品名称 |

### 5.4 模型层 (`app/lm/`)

#### lm_utils.py — LLM 客户端

基于 `langchain_openai.ChatOpenAI`，支持带缓存的客户端管理。

**关键函数**:

| 函数 | 说明 |
|------|------|
| `get_llm_client(model, json_mode)` | 获取带全局缓存的 ChatOpenAI 实例，支持 JSON 模式 |

**特点**:
- 缓存键为 `(model_name, json_mode)` 元组，避免重复创建
- 支持国产模型私有参数（如千问 `enable_thinking: False`）
- JSON 模式自动设置 `response_format: json_object`

#### embedding_utils.py — 嵌入向量生成

基于 `pymilvus.model.hybrid.BGEM3EmbeddingFunction` 的 BGE-M3 模型封装。

**关键函数**:

| 函数 | 说明 |
|------|------|
| `get_bge_m3_ef()` | 单例模式获取 BGE-M3 模型实例 |
| `generate_embeddings(texts)` | 为文本列表生成稠密+稀疏向量，返回 `{"dense": [...], "sparse": [...]}` |

**特点**:
- 模型原生 L2 归一化，适配 Milvus IP 内积检索
- 稀疏向量 CSR 格式转字典格式，解决序列化问题
- 稠密向量维度 1024

#### reranker_utils.py — 重排序模型

基于 `FlagEmbedding.FlagReranker` 的 BGE-Reranker 封装。

**关键函数**:

| 函数 | 说明 |
|------|------|
| `get_reranker_model()` | 单例模式获取 BGE-Reranker 实例，含 Monkey-patch 兼容 transformers 5.x |

**特点**:
- 通过 Monkey-patch 修复 `compute_score_single_gpu` 方法，兼容新版 transformers
- 支持 `normalize=True` 输出 0~1 之间的分数

### 5.5 导入流程 (`app/import_process/`)

#### agent/main_graph.py — 导入主图

**流程编排**:

```python
workflow = StateGraph(ImportGraphState)
workflow.add_node("node_entry", node_entry)
workflow.add_node("node_pdf_to_md", node_pdf_to_md)
# ... 添加其他节点
workflow.set_entry_point("node_entry")

# 条件路由：根据文件类型分发
def after_entry_node(state):
    if state['is_md_read_enabled']:
        return "node_md_img"
    elif state['is_pdf_read_enabled']:
        return "node_pdf_to_md"
    else:
        return END

workflow.add_conditional_edges("node_entry", after_entry_node, {...})
workflow.add_edge("node_pdf_to_md", "node_md_img")
workflow.add_edge("node_md_img", "node_document_split")
# ... 串行边
kb_import_app = workflow.compile()
```

#### agent/state.py — 导入流程状态

```python
class ImportGraphState(TypedDict):
    task_id: str              # 任务唯一 ID
    is_md_read_enabled: bool  # 是否启用 MD 路径
    is_pdf_read_enabled: bool # 是否启用 PDF 路径
    local_dir: str            # 输出目录
    local_file_path: str      # 原始输入文件路径
    file_title: str           # 文件标题
    pdf_path: str             # PDF 路径
    md_path: str              # MD 路径
    md_content: str           # MD 全文内容
    chunks: list              # 切片列表
    item_name: str            # 识别的主体名称
    embeddings_content: list  # 向量数据列表
```

#### api/server.py — 导入服务接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/import/html` | GET | 返回导入页面 HTML |
| `/upload` | POST | 上传文件，异步触发导入流程 |
| `/status/{task_id}` | GET | 查询任务状态和进度 |

**核心流程**: 文件上传 → 生成 task_id → 保存到 `output/YYYYmmdd/task_id/` → `BackgroundTasks` 异步执行 `invoke_import_graph`

### 5.6 查询流程 (`app/query_process/`)

#### agent/main_graph.py — 查询主图

**流程编排**:

```python
query_graph = StateGraph(QueryGraphState)
# 添加 7 个节点
query_graph.set_entry_point("node_item_name_confirm")

# 条件路由：item_name 确认失败则直接输出答案
def node_item_name_confirm_after_router(state):
    if state['answer']:
        return "node_answer_output"
    # 并发执行三路检索
    return "node_search_embedding", "node_search_embedding_hyde", "node_web_search_mcp"

query_graph.add_conditional_edges(...)
# 三路检索汇聚到 node_rrf
query_graph.add_edge("node_search_embedding", "node_rrf")
query_graph.add_edge("node_search_embedding_hyde", "node_rrf")
query_graph.add_edge("node_web_search_mcp", "node_rrf")
query_graph.add_edge("node_rrf", "node_rerank")
query_graph.add_edge("node_rerank", "node_answer_output")
query_app = query_graph.compile()
```

#### agent/state.py — 查询流程状态

```python
class QueryGraphState(TypedDict):
    session_id: str              # 会话 ID
    original_query: str          # 用户原始问题
    embedding_chunks: list       # 向量检索结果
    hyde_embedding_chunks: list  # HyDE 检索结果
    web_search_docs: list        # 联网搜索结果
    rrf_chunks: list             # RRF 融合结果
    reranked_docs: list          # 重排序结果
    prompt: str                  # 组装好的 Prompt
    answer: str                  # 最终答案
    item_names: List[str]        # 商品名称列表
    rewritten_query: str         # 改写后的问题
    history: list                # 历史对话
    is_stream: bool              # 是否流式输出
    image_urls: List[str]        # 图片 URL 列表
```

#### api/server.py — 查询服务接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/query/html` | GET | 返回对话页面 HTML |
| `/health` | GET | 健康检查 |
| `/query` | POST | 发起查询，支持流式/非流式 |
| `/stream/{session_id}` | GET | SSE 流式获取结果 |
| `/history/{session_id}` | GET | 查询历史对话记录 |
| `/history/{session_id}` | DELETE | 清空历史对话记录 |

**流式处理流程**: 创建 SSE 队列 → 异步执行 `run_query_graph` → 各节点通过 `push_to_session` 推送进度 → 前端通过 `/stream/{session_id}` 接收 SSE 事件

### 5.7 工具层 (`app/utils/`)

#### task_utils.py — 任务追踪

内存态任务状态管理，存储于全局字典中。

**关键数据结构**:

```python
_tasks_running_list: Dict[str, List[str]]  # 进行中节点列表
_tasks_done_list: Dict[str, List[str]]     # 已完成节点列表
_tasks_status: Dict[str, str]              # 任务状态
_tasks_result: Dict[str, Dict[str, str]]   # 任务结果
```

**关键函数**:

| 函数 | 说明 |
|------|------|
| `add_running_task(task_id, node_name, is_stream)` | 添加进行中节点 |
| `add_done_task(task_id, node_name, is_stream)` | 添加已完成节点（自动从 running 移除） |
| `update_task_status(task_id, status_name, push_queue)` | 更新任务状态，可选推送 SSE |
| `get_task_status(task_id)` | 获取任务状态 |
| `set_task_result(task_id, key, value)` | 存储任务结果 |
| `get_task_result(task_id, key)` | 获取任务结果 |
| `clear_task(task_id)` | 清理任务数据 |

**节点名中文映射**:

```python
_NODE_NAME_TO_CN = {
    "node_entry": "检查文件",
    "node_pdf_to_md": "PDF转Markdown",
    "node_md_img": "Markdown图片处理",
    "node_item_name_recognition": "主体名称识别",
    "node_document_split": "文档切分",
    "node_bge_embedding": "向量生成",
    "node_import_milvus": "导入向量库",
    "node_item_name_confirm": "确认问题产品",
    "node_search_embedding": "切片搜索",
    "node_search_embedding_hyde": "切片搜索(假设性文档)",
    "node_web_search_mcp": "网络搜索",
    "node_rrf": "倒排融合",
    "node_rerank": "重排序",
    "node_answer_output": "生成答案",
}
```

#### sse_utils.py — SSE 流式推送

基于 `queue.Queue` 的 SSE 事件推送系统。

**事件类型**:

```python
class SSEEvent:
    READY = "ready"       # 连接建立
    PROGRESS = "progress" # 任务节点进度
    DELTA = "delta"       # LLM 流式输出增量
    FINAL = "final"       # 最终完整答案
    ERROR = "error"       # 错误信息
    CLOSE = "__close__"   # 关闭连接信号
```

**关键函数**:

| 函数 | 说明 |
|------|------|
| `create_sse_queue(session_id)` | 为 session 创建 SSE 队列 |
| `push_to_session(session_id, event, data)` | 向指定 session 推送事件 |
| `sse_generator(session_id, request)` | FastAPI StreamingResponse 生成器 |
| `remove_sse_queue(session_id)` | 清理 SSE 队列 |

#### rate_limit_utils.py — API 速率限制

滑动窗口限流器，使用 `deque` 维护请求时间戳。

```python
def apply_api_rate_limit(max_requests=500, window_seconds=60):
    """窗口内请求数超上限则自动等待"""
```

#### escape_milvus_string_utils.py — Milvus 字符串转义

```python
def escape_milvus_string(value: str) -> str:
    """转义反斜杠、双引号、换行符等特殊字符"""
```

#### normalize_sparse_vector.py — 稀疏向量归一化

```python
def normalize_sparse_vector(sparse_vec):
    """对稀疏向量 dict 做 L2 归一化"""
```

### 5.8 MCP 模块 (`app/mcp/`)

包含 MCP (Model Context Protocol) 协议的学习示例代码：
- `mcp_stdio/01_mcp_stdio_server.py` — MCP STDIO 服务端示例
- `mcp_stdio/02_mcp_stdio_client.py` — MCP STDIO 客户端示例
- `mcp_langchain/01_mcp_langchain_adapter.py` — LangChain 适配器示例

### 5.9 SSE 模块 (`app/sse/`)

包含 SSE (Server-Sent Events) 技术的学习示例代码（step1~step5），逐步演示 SSE 实现。

### 5.10 测试模块 (`test/`)

| 文件 | 说明 |
|------|------|
| `01_test_import_maingraph.py` | 导入主图全流程测试 |
| `02_test_query_maingreph.py` | 查询主图全流程测试 |
| `03_test_titoken.py` | Token 计算测试 |
| `server.py` | 测试服务器 |

---

## 6. 关键数据结构

### 6.1 ImportGraphState

[import_process/agent/state.py](file:///workspace/app/import_process/agent/state.py)

```python
class ImportGraphState(TypedDict):
    task_id: str              # 任务唯一 ID
    is_md_read_enabled: bool  # 是否启用 MD 路径
    is_pdf_read_enabled: bool # 是否启用 PDF 路径
    local_dir: str            # 输出目录
    local_file_path: str      # 原始输入文件路径
    file_title: str           # 文件标题（去掉后缀）
    pdf_path: str             # PDF 文件路径
    md_path: str              # Markdown 文件路径
    md_content: str           # Markdown 全文内容
    chunks: list              # 切片列表 [{title, content, file_title, part, parent_title, item_name, dense_vector, sparse_vector}]
    item_name: str            # 识别出的主体名称
    embeddings_content: list  # 向量数据列表
```

### 6.2 QueryGraphState

[query_process/agent/state.py](file:///workspace/app/query_process/agent/state.py)

```python
class QueryGraphState(TypedDict):
    session_id: str              # 会话唯一标识
    original_query: str          # 用户原始问题
    embedding_chunks: list       # 向量检索结果
    hyde_embedding_chunks: list  # HyDE 检索结果
    web_search_docs: list        # 联网搜索结果
    rrf_chunks: list             # RRF 融合排序后的切片
    reranked_docs: list          # 重排序后的最终 Top-K 文档
    prompt: str                  # 组装好的 Prompt
    answer: str                  # 最终生成的答案
    item_names: List[str]        # 提取出的商品名称
    rewritten_query: str         # 改写后的问题
    history: list                # 历史对话记录
    is_stream: bool              # 是否流式输出
    image_urls: List[str]        # 图片 URL 列表
```

### 6.3 Milvus 向量数据库 Schema

#### 文档级索引：`kb_item_names`

| 字段名 | 类型 | 说明 |
|--------|------|------|
| pk | INT64 (自增主键) | 文档级唯一标识 |
| file_title | VARCHAR(512) | 原始文档名称 |
| item_name | VARCHAR(512) | 文档核心主体 |
| dense_vector | FLOAT_VECTOR(1024) | 语义向量（IP 相似度） |
| sparse_vector | SPARSE_FLOAT_VECTOR | 关键词向量（IP 相似度） |

#### 切片级索引：`kb_chunks`

| 字段名 | 类型 | 说明 |
|--------|------|------|
| chunk_id | INT64 (自增主键) | 切片唯一标识 |
| content | VARCHAR(65535) | 切片文本内容 |
| title | VARCHAR(512) | 标题路径 |
| parent_title | VARCHAR(512) | 父级标题 |
| part | INT8 | 分段标识 |
| file_title | VARCHAR(512) | 关联原始文档 |
| item_name | VARCHAR(512) | 关联核心主体 |
| dense_vector | FLOAT_VECTOR(1024) | 语义向量 |
| sparse_vector | SPARSE_FLOAT_VECTOR | 关键词向量 |

---

## 7. 依赖关系

### 外部服务依赖

```
┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│  Milvus  │  │  MinIO   │  │ MongoDB  │  │ MinerU   │  │  LLM API │
│ 向量数据库│  │ 对象存储  │  │ 历史记录  │  │ PDF解析  │  │(Qwen等)  │
└────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
     │             │             │             │             │
     └─────────────┴─────────────┴─────────────┴─────────────┘
                              │
                        ┌─────┴─────┐
                        │  掌柜智库   │
                        └───────────┘
```

### Python 包依赖

| 包名 | 用途 |
|------|------|
| `langgraph` | 工作流编排（StateGraph） |
| `langchain`, `langchain_openai`, `langchain_community` | LLM 调用框架 |
| `langchain_text_splitters` | 文档切片 |
| `pymilvus` | Milvus 向量数据库客户端 |
| `minio` | MinIO 对象存储客户端 |
| `pymongo` | MongoDB 客户端 |
| `FlagEmbedding` | BGE-M3 嵌入 + BGE-Reranker 重排序 |
| `torch` | 深度学习框架 |
| `fastapi`, `uvicorn` | Web 框架 |
| `python-multipart` | 文件上传支持 |
| `loguru` | 日志系统 |
| `python-dotenv` | 环境变量管理 |
| `requests` | HTTP 请求 |
| `openai-agents` | MCP 协议支持 |
| `numpy` | 数值计算 |
| `regex` | 正则表达式 |

### 模块间依赖关系

```
app/import_process/api/server.py
  └── app/import_process/agent/main_graph.py
        └── app/import_process/agent/nodes/*.py
              ├── app/clients/milvus_utils.py
              ├── app/clients/minio_utils.py
              ├── app/clients/mongo_history_utils.py
              ├── app/lm/lm_utils.py
              ├── app/lm/embedding_utils.py
              ├── app/lm/reranker_utils.py
              ├── app/core/logger.py
              ├── app/core/load_prompt.py
              ├── app/utils/task_utils.py
              ├── app/utils/sse_utils.py
              └── app/conf/*.py

app/query_process/api/server.py
  └── app/query_process/agent/main_graph.py
        └── app/query_process/agent/nodes/*.py
              └── (同上依赖)
```

---

## 8. 项目运行方式

### 环境准备

1. **安装依赖**（使用 uv）:

```bash
# 安装 uv
pip install uv

# 创建虚拟环境并安装依赖
uv venv
uv pip install -r requirements.txt  # 或通过 pyproject.toml
```

2. **配置环境变量**:

在项目根目录创建 `.env` 文件，参考配置项：

```env
# LLM 配置
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=your_api_key
LLM_DEFAULT_MODEL=qwen3-32b
VL_MODEL=qwen-vl-plus
LLM_DEFAULT_TEMPERATURE=0.1

# Embedding 配置
BGE_M3_PATH=BAAI/bge-m3
BGE_DEVICE=cpu
BGE_FP16=False

# Reranker 配置
BGE_RERANKER_LARGE=BAAI/bge-reranker-v2-m3
BGE_RERANKER_DEVICE=cpu
BGE_RERANKER_FP16=False

# Milvus 配置
MILVUS_URL=http://localhost:19530
CHUNKS_COLLECTION=kb_chunks
ITEM_NAME_COLLECTION=kb_item_names

# MinIO 配置
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=kb-images
MINIO_IMG_DIR=/images
MINIO_SECURE=False

# MinerU 配置
MINERU_BASE_URL=https://mineru.net/api/v4
MINERU_API_TOKEN=your_token

# MongoDB 配置
MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=kb_rag

# MCP 联网搜索
MCP_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp

# 日志配置
LOG_CONSOLE_ENABLE=True
LOG_CONSOLE_LEVEL=INFO
LOG_FILE_ENABLE=True
LOG_FILE_LEVEL=INFO
LOG_FILE_RETENTION=7 days
```

3. **启动外部服务**:

```bash
# Milvus (Docker)
docker run -d --name milvus-standalone \
  -p 19530:19530 -p 9091:9091 \
  milvusdb/milvus:latest

# MinIO (Docker)
docker run -d --name minio \
  -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  minio/minio server /data --console-address ":9001"

# MongoDB (Docker)
docker run -d --name mongo \
  -p 27017:27017 \
  mongo:latest
```

### 启动服务

**导入服务** (端口 8000):

```bash
cd /workspace
python -m app.import_process.api.server
# 或
python app/import_process/api/server.py
```

访问 http://localhost:8000/import/html 打开导入页面。

**查询服务** (端口 8001):

```bash
cd /workspace
python -m app.query_process.api.server
# 或
python app/query_process/api/server.py
```

访问 http://localhost:8001/query/html 打开对话页面。

### 运行测试

```bash
# 测试导入主图
python app/import_process/agent/main_graph.py

# 测试查询主图
python test/02_test_query_maingreph.py

# 单独测试各节点
python app/import_process/agent/nodes/node_entry.py
python app/import_process/agent/nodes/node_pdf_to_md.py
python app/query_process/agent/nodes/node_item_name_confirm.py
# ... 其他节点同理
```

---

## 9. 配置说明

### 核心配置项

| 配置分类 | 环境变量 | 说明 |
|----------|----------|------|
| **LLM** | `OPENAI_BASE_URL` | LLM API 地址 |
| | `OPENAI_API_KEY` | API 密钥 |
| | `LLM_DEFAULT_MODEL` | 默认文本模型（如 `qwen3-32b`） |
| | `VL_MODEL` | 多模态视觉模型（如 `qwen-vl-plus`） |
| **Embedding** | `BGE_M3_PATH` | BGE-M3 模型路径或 HuggingFace ID |
| | `BGE_DEVICE` | 运行设备（`cpu` / `cuda:0`） |
| | `BGE_FP16` | 是否启用半精度 |
| **Reranker** | `BGE_RERANKER_LARGE` | BGE-Reranker 模型路径 |
| | `BGE_RERANKER_DEVICE` | 运行设备 |
| | `BGE_RERANKER_FP16` | 是否启用半精度 |
| **Milvus** | `MILVUS_URL` | Milvus 服务地址 |
| | `CHUNKS_COLLECTION` | 切片集合名 |
| | `ITEM_NAME_COLLECTION` | 文档级索引集合名 |
| **MinIO** | `MINIO_ENDPOINT` | MinIO 服务地址 |
| | `MINIO_ACCESS_KEY` | 访问密钥 |
| | `MINIO_SECRET_KEY` | 秘密密钥 |
| | `MINIO_BUCKET_NAME` | 存储桶名 |
| | `MINIO_IMG_DIR` | 图片存储目录 |
| | `MINIO_SECURE` | 是否 HTTPS |
| **MinerU** | `MINERU_BASE_URL` | MinerU API 地址 |
| | `MINERU_API_TOKEN` | API Token |
| **MongoDB** | `MONGO_URL` | MongoDB 连接地址 |
| | `MONGO_DB_NAME` | 数据库名 |
| **MCP** | `MCP_DASHSCOPE_BASE_URL` | 百炼 WebSearch MCP 地址 |
| **日志** | `LOG_CONSOLE_ENABLE` | 是否输出控制台日志 |
| | `LOG_CONSOLE_LEVEL` | 控制台日志级别 |
| | `LOG_FILE_ENABLE` | 是否输出文件日志 |
| | `LOG_FILE_LEVEL` | 文件日志级别 |
| | `LOG_FILE_RETENTION` | 日志保留时间 |

---

> **文档生成时间**: 2026-07-28  
> **项目路径**: `/workspace`  
> **项目名称**: 掌柜智库 (SGG_KB_RAG) — 企业级私有知识库智能问答系统