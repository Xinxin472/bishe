# 应急救援智能体（知识图谱索引版）

本项目已从原向量索引改为**知识图谱索引**，并新增**知识图谱可视化页面**。

## 1. 主要改动

- 索引方式改为知识图谱：`generateData.py`
  - 扫描 `resource/` 目录中的文档
  - 自动切分文本块（chunk）
  - 抽取关键词作为概念节点
  - 生成 `main/model/kg_index.json`
- 检索与回答改为 KG 检索：`main/model/RAG.py`
  - 基于 query 关键词与 chunk 关键词重叠进行召回
  - 由大模型结合召回结果输出最终答案
- 新增知识图谱可视化界面：`static/graph.html`
  - 页面地址：`/graph`
  - 支持关键词过滤图谱
- 后端新增图谱接口：`/api/graph/data`

---

## 2. 目录和运行入口

- 后端入口：`app.py`
- 知识图谱构建：`generateData.py`
- 图谱索引文件：`main/model/kg_index.json`
- 聊天页面：`/`
- 图谱页面：`/graph`

---

## 3. 环境变量（可选）

可按需设置：

- `OPENAI_API_KEY`：模型 API Key（默认：`token-abc123`）
- `OPENAI_API_BASE`：模型服务地址（默认：`http://localhost:8888/v1`）
- `OPENAI_CHAT_MODEL`：模型名（默认：`qwen`）
- `KG_INDEX_PATH`：知识图谱索引路径（默认：`main/model/kg_index.json`）

---

## 4. Linux 一键运行（推荐）

已提供一键脚本：`scripts/run_all.sh`

脚本功能：

1. 创建并激活 Python 虚拟环境
2. 安装 `requirements.txt`
3. 自动构建知识图谱索引（`python generateData.py`）
4. 启动 FastAPI 服务（`python app.py`）

### 4.1 在 Linux 服务器上执行

```bash
cd /path/to/Emergency-LLM-test
chmod +x scripts/run_all.sh
./scripts/run_all.sh
```

默认监听：`0.0.0.0:5666`

---

## 5. 你是 Windows 用户：通过 SSH 使用

### 第一步：SSH 登录服务器

```powershell
ssh <your_user>@<server_ip>
```

### 第二步：进入项目并一键启动

```bash
cd /path/to/Emergency-LLM-test
chmod +x scripts/run_all.sh
./scripts/run_all.sh
```

### 第三步：浏览器访问

- 聊天页：`http://<server_ip>:5666/`
- 图谱页：`http://<server_ip>:5666/graph`

如果服务器有防火墙，请放行 `5666` 端口。

---

## 6. 单独执行（可选）

### 6.1 仅重建知识图谱索引

```bash
python generateData.py
```

### 6.2 仅启动后端

```bash
python app.py
```

