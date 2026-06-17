# 掌柜智库 (SGG KB RAG) — Code Wiki

> **项目名称**: 掌柜智库 (sgg_KB_RAG)  
> **项目定位**: 基于 LangGraph + Milvus + BGE-M3 的企业级 RAG 知识库问答系统  
> **技术栈**: Python / LangGraph / FastAPI / Milvus / MinIO / MongoDB / BGE-M3 / MinerU / 千问(通义)大模型  
> **生成日期**: 2026-06-17

---

## 目录

1. [项目整体架构](#1-项目整体架构)
2. [目录结构总览](#2-目录结构总览)
3. [核心模块详解](#3-核心模块详解)
   - 3.1 [core — 核心基础层](#31-core--核心基础层)
   - 3.2 [conf — 配置层](#32-conf--配置层)
   - 3.3 [clients — 外部客户端层](#33-clients--外部客户端层)
   - 3.4 [lm — 语言模型层](#34-lm--语言模型层)
   - 3.5 [import_process — 知识导入流程](#35-import_process--知识导入流程)
   - 3.6 [query_process — 知识检索流程](#36-query_process--知识检索流程)
   - 3.7 [utils — 工具层](#37-utils--工具层)
   - 3.8 [prompts — 提示词模板](#38-prompts--提示词模板)
   - 3.9 [mcp — 外部工具集成](#39-mcp--外部工具集成)
   - 3.10 [tool — 模型下载工具](#310-tool--模型下载工具)
   - 3.11 [sse — SSE 学习示例](#311-sse--sse-学习示例)
4. [项目运行方式](#4-项目运行方式)
5. [依赖关系图](#5-依赖关系图)
6. [数据流与状态管理](#6-数据流与状态管理)
7. [外部服务依赖](#7-外部服务依赖)

---

## 1. 项目整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        前端页面 (HTML)                           │
│           import.html (导入)  │  chat.html (问答)                │
└──────────────────────────────┬──────────────────────────────────┘
                               │ HTTP / SSE
┌──────────────────────────────┴──────────────────────────────────┐
│                      FastAPI 服务层                              │
│   ┌─────────────────────┐   ┌─────────────────────┐             │
│   │ Import API Server   │   │ Query API Server    │             │
│   │ (Port 8000)         │   │ (Port 8001)         │             │
│   └─────────┬───────────┘   └─────────┬───────────┘             │
└─────────────┼─────────────────────────┼─────────────────────────┘
              │                         │
┌─────────────┴─────────────────────────┴─────────────────────────┐
│                     LangGraph 工作流引擎                         │
│                                                                 │
│  ┌─────────────── 导入流程 (Import Graph) ──────────────────┐   │
│  │  Entry → PDF2MD → MD_IMG → Split → ItemName → Embedding │   │
│  │                                                 ↓        │   │
│  │                                            Milvus入库    │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
│  ┌─────────────── 检索流程 (Query Graph) ───────────────────┐   │
│  │  ItemName确认 → 三路并行召回 → RRF融合 → Rerank → 答案生成│   │
│  │       ↓              ↓              ↓          ↓          │   │
│  │  [向量检索] [HyDE检索] [MCP网络搜索]  [融合排序] [LLM输出] │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
              │                         │
┌─────────────┴─────────────────────────┴─────────────────────────┐
│                      外部服务依赖层                              │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐           │
│  │ Milvus   │ │ MinIO    │ │ MongoDB  │ │ MinerU   │           │
│  │向量数据库│ │对象存储  │ │历史记录  │ │PDF解析   │           │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘           │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐                        │
│  │BGE-M3    │ │BGE-      │ │ 百炼MCP  │                        │
│  │Embedding │ │Reranker  │ │网络搜索  │                        │
│  └──────────┘ └──────────┘ └──────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

项目采用 **两层服务架构**：

| 服务 | 端口 | 职责 |
|------|------|------|
| Import API Server | 8000 | 文件上传、PDF 解析、文档入库 |
| Query API Server | 8001 | 用户问答、知识检索、答案生成 |

两条 **LangGraph 工作流** 分别对应知识导入和知识检索，通过 `StateGraph` 管理节点间的数据流转。

---

## 2. 目录结构总览

```
sgg_KB_RAG/
├── app/                          # 主应用代码
│   ├── core/                     # 核心基础层 (日志、提示词加载)
│   │   ├── logger.py             # 日志工具 (基于 loguru)
│   │   └── load_prompt.py        # 提示词模板加载器
│   ├── conf/                     # 配置层 (从.env读取配置)
│   │   ├── embedding_config.py   # BGE-M3 嵌入模型配置
│   │   ├── lm_config.py          # 大语言模型配置 (千问API)
│   │   ├── milvus_config.py      # Milvus 向量数据库配置
│   │   ├── minio_config.py       # MinIO 对象存储配置
│   │   ├── mineru_config.py      # MinerU PDF解析服务配置
│   │   ├── reranker_config.py    # BGE-Reranker 重排序模型配置
│   │   └── bailian_mcp_config.py # 百炼MCP网络搜索配置
│   ├── clients/                  # 外部服务客户端
│   │   ├── milvus_utils.py       # Milvus 客户端 (单例 + 混合搜索)
│   │   ├── minio_utils.py        # MinIO 客户端 (单例 + 桶管理)
│   │   ├── minio_utils_new.py    # MinIO 客户端新版
│   │   ├── mongo_history_utils.py # MongoDB 历史记录管理
│   │   └── mongo_history_utils_new.py
│   ├── lm/                       # 语言模型工具层
│   │   ├── embedding_utils.py    # BGE-M3 向量生成 (单例 + 批量)
│   │   ├── lm_utils.py           # LLM 客户端 (带缓存 + JSON模式)
│   │   └── reranker_utils.py     # BGE-Reranker 重排序 (Monkey-patch)
│   ├── import_process/           # 知识导入流程
│   │   ├── agent/
│   │   │   ├── main_graph.py     # 导入工作流定义 (StateGraph)
│   │   │   ├── state.py          # 导入流程状态 (ImportGraphState)
│   │   │   └── nodes/            # 7个导入节点
│   │   │       ├── node_entry.py              # 节点1: 入口/文件类型识别
│   │   │       ├── node_pdf_to_md.py          # 节点2: PDF→Markdown
│   │   │       ├── node_md_img.py             # 节点3: 图片处理
│   │   │       ├── node_document_split.py     # 节点4: 文档切分
│   │   │       ├── node_item_name_recognition.py # 节点5: 主体识别
│   │   │       ├── node_bge_embedding.py      # 节点6: 向量化
│   │   │       └── node_import_milvus.py      # 节点7: Milvus入库
│   │   ├── api/
│   │   │   └── server.py         # 导入API服务 (FastAPI, Port 8000)
│   │   └── page/
│   │       └── import.html       # 导入页面
│   ├── query_process/            # 知识检索流程
│   │   ├── agent/
│   │   │   ├── main_graph.py     # 检索工作流定义 (StateGraph)
│   │   │   ├── state.py          # 检索流程状态 (QueryGraphState)
│   │   │   └── nodes/            # 7个检索节点
│   │   │       ├── node_item_name_confirm.py    # 节点1: 商品名确认
│   │   │       ├── node_search_embedding.py     # 节点2: 向量检索
│   │   │       ├── node_search_embedding_hyde.py # 节点3: HyDE检索
│   │   │       ├── node_web_search_mcp.py       # 节点4: MCP网络搜索
│   │   │       ├── node_rrf.py                  # 节点5: RRF融合
│   │   │       ├── node_rerank.py               # 节点6: 精排
│   │   │       └── node_answer_output.py        # 节点7: 答案生成
│   │   ├── api/
│   │   │   └── server.py         # 检索API服务 (FastAPI, Port 8001)
│   │   └── page/
│   │       └── chat.html         # 聊天页面
│   ├── utils/                    # 通用工具层
│   │   ├── path_util.py          # 项目路径工具
│   │   ├── task_utils.py         # 任务状态追踪 (内存态)
│   │   ├── sse_utils.py          # SSE 流式推送工具
│   │   ├── rate_limit_utils.py   # API 速率限制
│   │   ├── format_utils.py       # JSON 格式化
│   │   ├── normalize_sparse_vector.py # 稀疏向量归一化
│   │   └── escape_milvus_string_utils.py # Milvus字符串转义
│   ├── mcp/                      # MCP协议集成
│   │   ├── mcp_langchain/        # LangChain MCP适配器
│   │   └── mcp_stdio/            # MCP stdio示例
│   ├── sse/                      # SSE学习示例
│   └── tool/                     # 工具脚本
│       ├── download_bgem3.py     # 下载BGE-M3模型
│       └── download_reranker.py  # 下载Reranker模型
├── prompts/                      # 提示词模板
│   ├── answer_out.prompt         # 最终答案生成提示词
│   ├── hyde_prompt.prompt        # HyDE假设性答案生成
│   ├── image_summary.prompt      # 图片内容总结
│   ├── item_name_recognition.prompt # 商品名识别
│   ├── product_recognition_system.prompt # 商品识别系统提示
│   └── rewritten_query_and_itemnames.prompt # 问题重写+商品名提取
├── doc/                          # 测试文档 (PDF)
├── output/                       # 处理输出目录
├── test/                         # 测试文件
├── .env                          # 环境变量配置
└── .gitignore
```

---

## 3. 核心模块详解

### 3.1 core — 核心基础层

#### [logger.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/core/logger.py)

项目统一日志工具，基于 **loguru** 实现。

| 组件 | 说明 |
|------|------|
| `init_logger()` | 初始化全局日志配置，支持 `.env` 配置控制台/文件双输出 |
| `logger` | 全局 loguru 实例，通过 `patch(fix_log_position)` 实现业务代码调用位置精准定位 |
| `node_log(node_name)` | **节点日志装饰器**，自动记录节点开始/完成/耗时/异常 |
| `step_log(step_name)` | **步骤日志装饰器**，自动记录步骤开始/完成/耗时/异常 |

**日志格式**: `时间 | 级别 | 模块名:函数名:行号 - 消息`

#### [load_prompt.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/core/load_prompt.py)

提示词模板加载与渲染工具。

| 函数 | 说明 |
|------|------|
| `load_prompt(name, **kwargs)` | 从 `prompts/` 目录加载 `.prompt` 文件，并用 `str.format()` 渲染变量占位符 |

---

### 3.2 conf — 配置层

所有配置类均使用 `@dataclass` 定义，从 `.env` 文件读取环境变量。

| 模块 | 配置类 | 核心字段 |
|------|--------|----------|
| [embedding_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/embedding_config.py) | `EmbeddingConfig` | `bge_m3_path`, `bge_m3`, `bge_device`, `bge_fp16` |
| [lm_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/lm_config.py) | `LLMConfig` | `base_url`, `api_key`, `lv_model`, `llm_model`, `llm_temperature` |
| [milvus_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/milvus_config.py) | `MilvusConfig` | `milvus_url`, `chunks_collection`, `item_name_collection` |
| [minio_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/minio_config.py) | `MinIOConfig` | `endpoint`, `access_key`, `secret_key`, `bucket_name`, `minio_img_dir`, `minio_secure` |
| [mineru_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/mineru_config.py) | `MineruConfig` | `base_url`, `api_key` |
| [reranker_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/reranker_config.py) | `RerankerConfig` | `bge_reranker_large`, `bge_reranker_device`, `bge_reranker_fp16` |
| [bailian_mcp_config.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/conf/bailian_mcp_config.py) | `McpConfig` | `mcp_base_url`, `api_key` |

---

### 3.3 clients — 外部客户端层

#### [milvus_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/clients/milvus_utils.py)

Milvus 向量数据库客户端，**单例模式**。

| 函数 | 说明 |
|------|------|
| `get_milvus_client()` | 获取 Milvus 客户端单例 |
| `create_hybrid_search_requests(dense_vec, sparse_vec, ...)` | 构建稠密+稀疏向量的混合搜索请求 |
| `hybrid_search(client, collection, reqs, ...)` | 执行混合搜索，使用 `WeightedRanker` 融合稠密/稀疏向量结果 |
| `fetch_chunks_by_chunk_ids(client, collection, chunk_ids, ...)` | 通过 chunk_id 主键批量查询切片数据 |

#### [minio_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/clients/minio_utils.py)

MinIO 对象存储客户端，**单例懒加载模式**。

| 函数 | 说明 |
|------|------|
| `get_minio_client()` | 获取 MinIO 客户端单例，首次调用时自动创建桶并设置公开读取策略 |

#### [mongo_history_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/clients/mongo_history_utils.py)

MongoDB 历史对话记录管理，**单例模式**。

| 函数 | 说明 |
|------|------|
| `get_history_mongo_tool()` | 获取 `HistoryMongoTool` 单例 |
| `save_chat_message(session_id, role, text, ...)` | 写入/更新单条会话记录 |
| `get_recent_messages(session_id, limit)` | 查询指定会话最近 N 条对话记录 |
| `clear_history(session_id)` | 清空指定会话所有历史记录 |
| `update_message_item_names(ids, item_names)` | 批量更新历史记录的商品名称 |

**索引**: `session_id + ts` 复合索引（升序会话ID + 降序时间戳）

---

### 3.4 lm — 语言模型层

#### [embedding_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/lm/embedding_utils.py)

BGE-M3 嵌入模型封装，**单例模式**。

| 函数 | 说明 |
|------|------|
| `get_bge_m3_ef()` | 获取 BGE-M3 模型单例，支持本地路径/自动下载 |
| `generate_embeddings(texts)` | 批量生成稠密(dense) + 稀疏(sparse)混合向量，自动将 CSR 稀疏矩阵转为 `{index: value}` 字典格式 |

**关键特性**: 模型原生 L2 归一化 (`normalize_embeddings=True`)，适配 Milvus IP 内积检索。

#### [lm_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/lm/lm_utils.py)

大语言模型客户端封装，**带缓存机制**。

| 函数 | 说明 |
|------|------|
| `get_llm_client(model, json_mode)` | 获取 `ChatOpenAI` 实例（支持千问等 OpenAI 兼容 API），缓存键为 `(模型名, JSON模式)` 元组 |

**特性**: 支持 JSON 标准化输出模式；千问模型专属参数 `enable_thinking=False`。

#### [reranker_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/lm/reranker_utils.py)

BGE-Reranker 重排序模型封装，**单例模式**。

| 函数 | 说明 |
|------|------|
| `get_reranker_model()` | 获取 `FlagReranker` 实例，通过 Monkey-patch 兼容 transformers 5.x |

---

### 3.5 import_process — 知识导入流程

#### 状态定义: [state.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/state.py)

```python
class ImportGraphState(TypedDict):
    task_id: str              # 任务唯一ID
    is_md_read_enabled: bool  # 是否启用MD读取路径
    is_pdf_read_enabled: bool # 是否启用PDF读取路径
    local_dir: str            # 工作目录
    local_file_path: str      # 原始输入文件路径
    file_title: str           # 文件标题
    pdf_path: str             # PDF文件路径
    md_path: str              # Markdown文件路径
    md_content: str           # Markdown全文内容
    chunks: list              # 切片列表
    item_name: str            # 识别出的主体名称
    embeddings_content: list  # 向量数据列表
```

#### 工作流: [main_graph.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/main_graph.py)

```
START → node_entry ─┬─→ node_pdf_to_md → node_md_img → node_document_split
                    │                                              ↓
                    └─→ node_md_img (MD文件直接进入)    node_item_name_recognition
                                                                   ↓
                                                          node_bge_embedding
                                                                   ↓
                                                          node_import_milvus → END
```

**条件路由**: `node_entry` 根据文件类型（.pdf / .md / 其他）走不同路径。

#### 节点详解

| 节点 | 文件 | 核心职责 |
|------|------|----------|
| **node_entry** | [node_entry.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_entry.py) | 入口节点：识别文件类型(.pdf/.md)，设置 `is_pdf_read_enabled`/`is_md_read_enabled`，提取 `file_title` |
| **node_pdf_to_md** | [node_pdf_to_md.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_pdf_to_md.py) | PDF转Markdown：调用 MinerU 服务上传PDF → 轮询获取解析结果 → 下载ZIP解压 → 读取MD内容 |
| **node_md_img** | [node_md_img.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_md_img.py) | 图片处理：扫描MD中图片引用 → 调用视觉模型(VL)生成图片描述 → 上传图片到MinIO → 替换MD中的本地图片路径为网络URL+描述 |
| **node_document_split** | [node_document_split.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_document_split.py) | 文档切分：按 `#` 标题分块(语义切分) → 超长块用 `RecursiveCharacterTextSplitter` 二次切分 → 备份 chunks.json |
| **node_item_name_recognition** | [node_item_name_recognition.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_item_name_recognition.py) | 主体识别：取前5个切片拼接上下文 → 调用LLM识别商品名称 → 将 item_name 向量存入 Milvus `item_name_collection` |
| **node_bge_embedding** | [node_bge_embedding.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_bge_embedding.py) | 向量化：批量生成稠密+稀疏向量（步长=5），拼合格式 `主体:{item_name},内容:{content}` |
| **node_import_milvus** | [node_import_milvus.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/agent/nodes/node_import_milvus.py) | Milvus入库：创建/检查集合 → 按 item_name 删除旧数据(幂等) → 插入新向量数据 |

#### API服务: [server.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/import_process/api/server.py)

| 接口 | 方法 | 说明 |
|------|------|------|
| `/import/html` | GET | 返回导入页面 HTML |
| `/upload` | POST | 上传文件，触发异步导入流程，返回 task_id 列表 |
| `/status/{task_id}` | GET | 查询任务处理进度和状态 |

---

### 3.6 query_process — 知识检索流程

#### 状态定义: [state.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/state.py)

```python
class QueryGraphState(TypedDict):
    session_id: str              # 会话唯一标识
    original_query: str          # 用户原始问题
    embedding_chunks: list       # 普通向量检索结果
    hyde_embedding_chunks: list  # HyDE检索结果
    web_search_docs: list        # 网络搜索结果
    rrf_chunks: list             # RRF融合排序结果
    reranked_docs: list          # 重排序后的Top-K文档
    prompt: str                  # 组装好的Prompt
    answer: str                  # 最终答案
    item_names: List[str]        # 提取的商品名称
    rewritten_query: str         # 改写后的问题
    history: list                # 历史对话记录
    is_stream: bool              # 是否流式输出
    image_urls: List[str]        # 图片URL列表
```

#### 工作流: [main_graph.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/main_graph.py)

```
                           ┌─→ node_search_embedding ─────┐
START → node_item_name_confirm ─┼─→ node_search_embedding_hyde ─┼─→ node_rrf → node_rerank → node_answer_output → END
                           └─→ node_web_search_mcp ───────┘
```

**条件路由**: `node_item_name_confirm` 根据是否成功识别商品名称决定：
- 成功识别 → 三路并行检索
- 识别失败 → 直接跳转到 `node_answer_output` 返回提示信息

#### 节点详解

| 节点 | 文件 | 核心职责 |
|------|------|----------|
| **node_item_name_confirm** | [node_item_name_confirm.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_item_name_confirm.py) | 商品名确认：LLM 提取问题中的商品名 + 问题重写 → 向量检索确认实体名 → 分词级确认(confirmed/options) → 保存用户消息到MongoDB |
| **node_search_embedding** | [node_search_embedding.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_search_embedding.py) | 向量检索：将 rewritten_query 向量化 → Milvus 混合搜索 (稠密0.9 + 稀疏0.1) → 过滤 `item_name in [...]` |
| **node_search_embedding_hyde** | [node_search_embedding_hyde.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_search_embedding_hyde.py) | HyDE检索：LLM 先生成假设性答案 → 答案+问题拼接向量化 → Milvus 混合搜索 |
| **node_web_search_mcp** | [node_web_search_mcp.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_web_search_mcp.py) | 网络搜索：通过百炼 MCP (Streamable HTTP) 调用 `bailian_web_search` 工具补充外部信息 |
| **node_rrf** | [node_rrf.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_rrf.py) | RRF融合：将多路召回结果进行倒数排名融合 (Reciprocal Rank Fusion)，公式 `1/(k+rank) * weight` |
| **node_rerank** | [node_rerank.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_rerank.py) | 精排：合并 RRF+Web 结果 → BGE-Reranker Cross-Encoder 打分 → 断崖检测动态截断 TopK |
| **node_answer_output** | [node_answer_output.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/agent/nodes/node_answer_output.py) | 答案生成：组装 Prompt → LLM 生成答案(支持流式/非流式) → 提取图片URL → 写入 MongoDB 历史 → SSE 推送 FINAL 事件 |

#### API服务: [server.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/query_process/api/server.py)

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 重定向到 `/query/html` |
| `/query/html` | GET | 返回聊天页面 HTML |
| `/health` | GET | 健康检查 |
| `/query` | POST | 提交查询（支持流式/非流式），body: `{query, session_id, is_stream}` |
| `/stream/{session_id}` | GET | SSE 流式获取结果 |
| `/history/{session_id}` | GET | 查询历史聊天记录，支持 `?limit=` 参数 |
| `/history/{session_id}` | DELETE | 清空指定会话历史记录 |

---

### 3.7 utils — 工具层

| 模块 | 核心功能 |
|------|----------|
| [path_util.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/path_util.py) | 项目根目录定位：通过向上查找 `.env` 文件确定项目根路径，导出 `PROJECT_ROOT` |
| [task_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/task_utils.py) | **内存态任务追踪**：`_tasks_running_list` / `_tasks_done_list` / `_tasks_status` / `_tasks_result` 四个字典 + 节点名中英文映射表。支持 SSE 进度推送 |
| [sse_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/sse_utils.py) | **SSE 流式推送**：`push_to_session()` 向特定会话推送事件；`sse_generator()` 作为 FastAPI `StreamingResponse` 的生成器；支持 `READY/PROGRESS/DELTA/FINAL/ERROR/CLOSE` 事件类型 |
| [rate_limit_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/rate_limit_utils.py) | **滑动窗口速率限制**：`apply_api_rate_limit()` 基于 `deque` 维护请求时间戳，防止触发第三方 API 限流 |
| [format_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/format_utils.py) | JSON 格式化工具：`format_state()` / `format_json()` |
| [normalize_sparse_vector.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/normalize_sparse_vector.py) | 稀疏向量 L2 归一化 |
| [escape_milvus_string_utils.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/utils/escape_milvus_string_utils.py) | Milvus 过滤表达式字符串转义（反斜杠/双引号/换行符） |

---

### 3.8 prompts — 提示词模板

| 文件 | 用途 | 占位符变量 |
|------|------|------------|
| [answer_out.prompt](file:///d:/Projects/SGG/sgg_KB_RAG/prompts/answer_out.prompt) | 最终答案生成 | `{context}`, `{history}`, `{item_names}`, `{question}` |
| [hyde_prompt.prompt](file:///d:/Projects/SGG/sgg_KB_RAG/prompts/hyde_prompt.prompt) | HyDE 假设性答案生成 | `{rewritten_query}` |
| [image_summary.prompt](file:///d:/Projects/SGG/sgg_KB_RAG/prompts/image_summary.prompt) | 图片内容总结 | `{root_folder}`, `{image_content[0]}`, `{image_content[1]}` |
| [item_name_recognition.prompt](file:///d:/Projects/SGG/sgg_KB_RAG/prompts/item_name_recognition.prompt) | 商品名称识别 | `{file_title}`, `{context}` |
| [product_recognition_system.prompt](file:///d:/Projects/SGG/sgg_KB_RAG/prompts/product_recognition_system.prompt) | 商品识别系统提示词 | 无 |
| [rewritten_query_and_itemnames.prompt](file:///d:/Projects/SGG/sgg_KB_RAG/prompts/rewritten_query_and_itemnames.prompt) | 问题重写+商品名提取 | `{history_text}`, `{query}` |

---

### 3.9 mcp — 外部工具集成

| 文件 | 说明 |
|------|------|
| [01_mcp_langchain_adapter.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/mcp/mcp_langchain/01_mcp_langchain_adapter.py) | LangChain MCP适配器示例：同时连接远程(高德地图)和本地 MCP 服务，创建 Agent |
| [01_mcp_stdio_server.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/mcp/mcp_stdio/01_mcp_stdio_server.py) | MCP stdio 服务端示例 |
| [02_mcp_stdio_client.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/mcp/mcp_stdio/02_mcp_stdio_client.py) | MCP stdio 客户端示例 |

---

### 3.10 tool — 模型下载工具

| 文件 | 说明 |
|------|------|
| [download_bgem3.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/tool/download_bgem3.py) | 从 ModelScope 下载 BAAI/bge-m3 模型 |
| [download_reranker.py](file:///d:/Projects/SGG/sgg_KB_RAG/app/tool/download_reranker.py) | 从 ModelScope 下载 BAAI/bge-reranker-large 模型 |

---

### 3.11 sse — SSE 学习示例

提供了从 Step1 到 Step5 的渐进式 SSE 学习示例（HTML + Python），用于演示从简单 SSE 到流式 LLM 输出的技术演进。

---

## 4. 项目运行方式

### 4.1 环境变量配置 (.env)

```env
# LLM 配置 (千问/通义)
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
OPENAI_API_KEY=sk-xxx
LLM_DEFAULT_MODEL=qwen3-32b
VL_MODEL=qwen-vl-plus
LLM_DEFAULT_TEMPERATURE=0.1

# Milvus 向量数据库
MILVUS_URL=http://localhost:19530
CHUNKS_COLLECTION=chunks_collection
ITEM_NAME_COLLECTION=item_name_collection
ENTITY_NAME_COLLECTION=entity_name_collection

# MinIO 对象存储
MINIO_ENDPOINT=localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin
MINIO_BUCKET_NAME=knowledge-base-files
MINIO_IMG_DIR=/upload-images
MINIO_SECURE=False

# MongoDB 历史记录
MONGO_URL=mongodb://localhost:27017
MONGO_DB_NAME=sgg_rag

# MinerU PDF 解析服务
MINERU_BASE_URL=https://mineru.net/api/v4
MINERU_API_TOKEN=xxx

# BGE-M3 嵌入模型
BGE_M3_PATH=D:/cache/modelscope/hub/models/BAAI/bge-m3
BGE_M3=BAAI/bge-m3
BGE_DEVICE=cuda:0
BGE_FP16=1

# BGE-Reranker 重排序模型
BGE_RERANKER_LARGE=D:/cache/modelscope/hub/models/rerank/BAAI/bge-reranker-large
BGE_RERANKER_DEVICE=cuda:0
BGE_RERANKER_FP16=1

# 百炼 MCP 网络搜索
MCP_DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/api/v1/mcps/WebSearch/mcp

# 日志
LOG_CONSOLE_ENABLE=True
LOG_CONSOLE_LEVEL=INFO
LOG_FILE_ENABLE=True
LOG_FILE_LEVEL=INFO
LOG_FILE_RETENTION=7 days
```

### 4.2 启动服务

```bash
# 1. 启动导入服务 (Port 8000)
cd app/import_process/api
python server.py

# 2. 启动检索服务 (Port 8001)
cd app/query_process/api
python server.py

# 3. 启动测试服务 (含 RAGAS 评估)
cd test
python server.py
```

### 4.3 模型下载

```bash
# 下载 BGE-M3 嵌入模型
python app/tool/download_bgem3.py

# 下载 BGE-Reranker 重排序模型
python app/tool/download_reranker.py
```

### 4.4 单元测试

每个节点文件都包含 `if __name__ == "__main__":` 测试入口，可独立运行验证：

```bash
# 测试导入流程各节点
python app/import_process/agent/nodes/node_entry.py
python app/import_process/agent/nodes/node_pdf_to_md.py
python app/import_process/agent/nodes/node_md_img.py
python app/import_process/agent/nodes/node_document_split.py
python app/import_process/agent/nodes/node_item_name_recognition.py
python app/import_process/agent/nodes/node_bge_embedding.py
python app/import_process/agent/nodes/node_import_milvus.py

# 测试检索流程各节点
python app/query_process/agent/nodes/node_item_name_confirm.py
python app/query_process/agent/nodes/node_search_embedding.py
python app/query_process/agent/nodes/node_search_embedding_hyde.py
python app/query_process/agent/nodes/node_web_search_mcp.py
python app/query_process/agent/nodes/node_rrf.py
python app/query_process/agent/nodes/node_rerank.py
python app/query_process/agent/nodes/node_answer_output.py
```

---

## 5. 依赖关系图

```
┌──────────────────────────────────────────────────────────────────────┐
│                          外部依赖                                     │
│  pymilvus │ minio │ pymongo │ fastapi │ langgraph │ langchain-openai │
│  FlagEmbedding │ loguru │ dotenv │ uvicorn │ openai-agents │         │
└──────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│                          conf (配置层)                                │
│  embedding_config │ lm_config │ milvus_config │ minio_config         │
│  mineru_config │ reranker_config │ bailian_mcp_config                │
└───────┬──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│                       core + clients + lm                            │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐             │
│  │ logger   │  │ milvus   │  │ minio    │  │ mongo    │             │
│  │ prompt   │  │ utils    │  │ utils    │  │ utils    │             │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                           │
│  │embedding │  │ lm_utils │  │ reranker │                           │
│  │ utils    │  │          │  │ utils    │                           │
│  └──────────┘  └──────────┘  └──────────┘                           │
└───────┬──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│                 import_process / query_process                       │
│  ┌─────────────────────┐  ┌─────────────────────┐                   │
│  │  agent/state.py     │  │  agent/state.py     │                   │
│  │  agent/main_graph.py│  │  agent/main_graph.py│                   │
│  │  agent/nodes/*.py   │  │  agent/nodes/*.py   │                   │
│  │  api/server.py      │  │  api/server.py      │                   │
│  └─────────────────────┘  └─────────────────────┘                   │
└───────┬──────────────────────────────────────────────────────────────┘
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│                          utils (工具层)                               │
│  task_utils │ sse_utils │ path_util │ rate_limit │ format │ escape   │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 6. 数据流与状态管理

### 6.1 导入流程数据流

```
用户上传PDF → task_id生成
    ↓
node_entry: 识别文件类型 → 设置 pdf_path, file_title, is_pdf_read_enabled
    ↓
node_pdf_to_md: MinerU PDF解析 → 设置 md_path, md_content
    ↓
node_md_img: 图片处理 → 更新 md_content (本地路径→MinIO网络URL)
    ↓
node_document_split: 文档切分 → 设置 chunks [{content, title, file_title, part, parent_title}]
    ↓
node_item_name_recognition: LLM识别商品名 → 设置 item_name, 更新每个chunk的item_name
    ↓
node_bge_embedding: 批量向量化 → 为每个chunk添加 dense_vector, sparse_vector
    ↓
node_import_milvus: 存入Milvus chunks_collection → 完成
```

### 6.2 检索流程数据流

```
用户提问 → session_id
    ↓
node_item_name_confirm: LLM提取商品名 + 问题重写 → item_names, rewritten_query
    ↓ (三路并行)
    ├─ node_search_embedding: 向量检索 → embedding_chunks
    ├─ node_search_embedding_hyde: HyDE检索 → hyde_embedding_chunks
    └─ node_web_search_mcp: 网络搜索 → web_search_docs
    ↓ (汇聚)
node_rrf: RRF融合排序 → rrf_chunks
    ↓
node_rerank: Cross-Encoder精排 + 断崖截断 → reranked_docs
    ↓
node_answer_output: LLM生成答案 → answer (流式推送SSE)
    ↓
MongoDB存储历史记录
```

### 6.3 任务状态追踪

所有任务状态存储在内存字典中（`task_utils.py`）：

| 状态 | 含义 |
|------|------|
| `pending` | 任务已创建，等待处理 |
| `processing` | 任务正在执行中 |
| `completed` | 任务执行成功 |
| `failed` | 任务执行失败 |

`add_running_task` / `add_done_task` 维护每个节点的执行历史，前端通过轮询 `/status/{task_id}` 获取进度。

---

## 7. 外部服务依赖

| 服务 | 用途 | 关键配置 |
|------|------|----------|
| **Milvus** | 向量数据库，存储文档切片和商品实体向量 | `MILVUS_URL` |
| **MinIO** | 对象存储，存放文档图片 | `MINIO_ENDPOINT`, `MINIO_BUCKET_NAME` |
| **MongoDB** | 对话历史记录存储 | `MONGO_URL`, `MONGO_DB_NAME` |
| **MinerU** | 远程 PDF 解析服务 (含 VLM 模型) | `MINERU_BASE_URL`, `MINERU_API_TOKEN` |
| **千问(通义) API** | 大语言模型 + 视觉模型 | `OPENAI_BASE_URL`, `OPENAI_API_KEY` |
| **BGE-M3** | 本地嵌入模型，生成稠密+稀疏向量 | `BGE_M3_PATH` |
| **BGE-Reranker** | 本地重排序模型 (Cross-Encoder) | `BGE_RERANKER_LARGE` |
| **百炼 MCP** | 阿里云百炼平台网络搜索 MCP 服务 | `MCP_DASHSCOPE_BASE_URL` |

---

> **文档版本**: v1.0  
> **生成工具**: Trae IDE (AI-Assisted)  
> **最后更新**: 2026-06-17