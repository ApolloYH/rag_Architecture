# 建筑领域 RAG 问答服务

## 项目简介

这是一个面向建筑领域资料问答的 RAG 项目发布版代码快照。

项目目标是把建筑规范、图文资料和结构化文本整理成可检索知识库，再通过向量检索、BM25 检索、重排模型和大语言模型，生成面向用户的问题回答。

当前发布目录只保留了项目的核心实现代码与必要样本文件，方便阅读、二次整理和对外展示，不保证拿到后可以直接运行。

## 核心能力

- 文本知识库构建：扫描文档目录，抽取文本并切分为适合向量化的片段。
- 图片知识库检索：基于图片对应的文本描述进行图片召回，并将结果映射回图片文件。
- 混合召回：同时使用 FAISS 向量检索和 BM25 词法检索，提升召回覆盖率。
- 结果重排：用 reranker 对候选片段重新排序，提升上下文质量。
- 拒答判定：在正式回答前先走 reject 索引和阈值判定，降低无关问题误答。
- LLM 生成：将召回上下文交给远程或本地大模型生成最终回答。

## 整体流程

### 1. 初始化阶段

- `FeatureStore` 负责文档预处理、文本切分、构建 `db_response` 和 `db_reject` 两套索引。
- 图片相关文本会单独构建 `picture_db_response` 和 `picture_db_reject`。
- 正负样本 JSON 用于更新文本问答和图片问答的拒答阈值。

### 2. 在线问答阶段

- Flask 接口接收用户问题。
- 先由 LLM 做问题判断或关键词抽取。
- 文本检索器与图片检索器并发召回候选内容。
- `Retriever` 合并 FAISS 和 BM25 结果，再做 rerank。
- 主提示词把检索结果喂给 LLM，输出最终答案。
- 如果命中图片结果，会额外返回图片路径列表。

## 目录说明

```text
upload/
├─ README.md
├─ config.example.ini
├─ main.py
├─ requirements.txt
├─ ragsearch/
│  ├─ __init__.py
│  ├─ feature_store.py
│  ├─ file_operation.py
│  ├─ llm_servers.py
│  ├─ openai_servers.py
│  └─ retriever.py
└─ resources/
   ├─ bad_picture_question.json
   ├─ bad_question.json
   ├─ good_picture_question.json
   └─ good_question.json
```

## 核心文件说明

### `main.py`

项目服务入口。

主要职责：

- 读取配置。
- 初始化文本检索器、图片检索器和 LLM 服务。
- 暴露 `/ask`、`/index`、`/images/<filename>` 等接口。
- 串联文本问答、图片召回、历史上下文维护与最终响应封装。

### `ragsearch/feature_store.py`

知识库构建核心模块。

主要职责：

- 预处理多种格式文档。
- Markdown/普通文本切分。
- 构建文本与图片的 response/reject 向量库。
- 为初始化阶段生成检索底座。

### `ragsearch/retriever.py`

检索与召回核心模块。

主要职责：

- 加载向量索引。
- 执行 reject 判定。
- 执行 BM25 召回。
- 合并 BM25 与向量召回结果。
- 调用 reranker 做最终排序。
- 通过 `CacheRetriever` 缓存检索器实例。

### `ragsearch/file_operation.py`

文件读取与预处理辅助模块。

支持的输入类型包括：

- Markdown
- TXT
- PDF
- Excel / CSV
- HTML
- Word / PPT 的预留逻辑

### `ragsearch/llm_servers.py`

模型接入层。

支持：

- 本地模型调用
- 远程模型调用
- Kimi / DeepSeek / 智谱 / OpenAI 兼容接口
- 请求节流与基础重试

### `ragsearch/openai_servers.py`

本地模型的 OpenAI 兼容服务脚本。

主要用于把本地模型包装成兼容 `/v1/chat/completions` 的接口，便于和上层问答逻辑对接。

## 为什么发布版不能直接运行

这份目录是“核心代码发布版”，不是完整可运行环境。以下内容故意没有放进来：

- 本地虚拟环境与依赖缓存
- FAISS 索引文件
- BM25 pickle 文件
- 图片资源和 OCR 产物
- `id_text_mapping.pkl`、`new_id_text_mapping.pkl` 等运行期映射文件
- 大量备份目录与历史实验文件
- 原始 API Key、本地绝对路径等敏感配置

如果后续要恢复成可运行版本，需要重新准备：

- 原始资料目录
- 预处理输出目录
- 向量索引
- 图片映射文件
- 正确的模型路径或 API Key

## 配置说明

发布版提供的是 `config.example.ini`，不是原项目的真实配置文件。

出于安全原因，以下信息已脱敏或改成占位符：

- 远程大模型 API Key
- 其他第三方平台 Token
- 本地绝对路径

## 适合的使用方式

- 作为项目汇报或代码归档材料
- 用于梳理项目架构和数据流
- 作为后续重构、迁移或重写的基础参考
- 提取其中的检索、重排和 LLM 接入思路

## 当前实现特点

- 项目明显分成“建库”和“在线问答”两部分。
- 文本检索与图片检索是并行执行的。
- 检索前有拒答阈值控制，属于比较典型的 RAG 防误答设计。
- 文本召回采用向量检索 + BM25 的混合模式，再经 reranker 收敛结果。
- 工程代码里保留了部分实验痕迹和路径写死问题，发布版只做了最小整理，没有做大规模重构。

## 后续建议

- 把硬编码路径统一改为相对路径或环境变量。
- 把文本问答和图片问答流程拆成独立服务模块。
- 单独抽离初始化脚本，避免和 Web 服务入口耦合。
- 对配置、日志、模型接入方式做标准化封装。
- 增加数据准备、建库、服务启动三段式说明文档。
