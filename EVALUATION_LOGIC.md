# 客服 RAG 评估逻辑说明

这份文档解释当前客服 RAG 项目的评估机制：评估数据怎么写、每个字段有什么用、程序如何调用正式 RAG 链路、分数怎么计算、报告会输出什么。

## 一句话理解

当前评估系统不是单独写一套假的问答流程，而是：

```text
人工评估数据集
  -> 正式 QuestionAnsweringService 逐题回答
  -> 可选 Langfuse trace
  -> 检索评估
  -> 答案评估
  -> 可选 LLM Judge
  -> 可选 RAGAS 语义评估
  -> 可选写入 Langfuse scores
  -> 输出 details.json 和 summary.csv
```

核心问题拆成两层看：

```text
1. 检索有没有找到正确客服政策或流程？
2. 找到资料以后，答案有没有准确、完整、符合客服边界？
```

人工标注字段和用途：

```text
relevant_evidence -> 评估检索是否找对资料
reference_answer  -> 评估整体答案方向是否正确
key_points        -> 评估答案是否覆盖关键处理步骤
```

## 运行入口

评估 API：

```text
POST /api/evaluations/run
```

示例：

```bash
curl -X POST http://127.0.0.1:8000/api/evaluations/run \
  -H "Content-Type: application/json" \
  -d '{
    "dataset_path": "eval/datasets/customer_service_eval_v1.json",
    "with_judge": false,
    "with_ragas": false,
    "publish_to_langfuse": false,
    "with_hybrid": true,
    "with_reranker": true
  }'
```

如果只是验证流程，建议先关闭 Judge：

```json
"with_judge": false
```

如果希望大模型额外做语义裁判，再打开：

```json
"with_judge": true
```

## 调用链路

```text
POST /api/evaluations/run
  -> EvaluationService.evaluate()
  -> load_evaluation_dataset()
  -> run_evaluation()
  -> QuestionAnsweringService.query()
  -> 当前正式客服 RAG 链路
  -> LangfuseRAGTracer，可选
  -> evaluate_retrieval()
  -> EmbeddingAnswerEvaluator.evaluate()
  -> QwenEvaluationJudge.evaluate()，可选
  -> RagasEvaluator.evaluate()，可选
  -> write_detail_report()
  -> write_summary_report()
  -> publish_evaluation_scores()，可选
```

关键文件：

| 文件 | 作用 |
|---|---|
| `eval/datasets/customer_service_eval_v1.json` | 客服场景人工评估数据集 |
| `src/api/routes/evaluation.py` | FastAPI 评估接口 |
| `src/services/evaluation_service.py` | 评估服务，负责装配一次评估运行 |
| `src/evaluation/dataset_loader.py` | 读取并校验评估数据集 |
| `src/evaluation/runner.py` | 评估主流程 |
| `src/evaluation/metrics/retrieval.py` | 检索评估 |
| `src/evaluation/metrics/answer.py` | 答案评估 |
| `src/evaluation/metrics/aggregate.py` | 单题分数和整体平均分 |
| `src/evaluation/ragas_evaluator.py` | 把项目评估样本转换为 RAGAS 输入并归一化 RAGAS 分数 |
| `src/evaluation/reporters/langfuse_reporter.py` | 把确定性指标、Judge 指标和 RAGAS 指标写入 Langfuse scores |
| `src/adapters/dashscope/evaluation_judge.py` | 可选 Qwen Judge |
| `src/evaluation/reporters/json_reporter.py` | 输出逐题明细 JSON |
| `src/evaluation/reporters/csv_reporter.py` | 输出汇总 CSV |
| `src/observability/rag_tracer.py` | 正式问答链路的 Langfuse trace 适配器 |
| `docker-compose.langfuse.yml` | 本地 Langfuse 服务栈 |

## 数据集字段

顶层结构：

```json
{
  "dataset_name": "customer_service_eval_v1",
  "source_document": "客服知识库示例文档",
  "language": "zh-CN",
  "description": "用于评估客服 RAG 系统是否能够准确检索并回答售后、物流、退款和账号相关问题。",
  "evaluation_dimensions": [
    "政策准确性",
    "处理流程覆盖",
    "用户问题相关性",
    "边界条件识别"
  ],
  "items": []
}
```

字段说明：

| 字段 | 作用 |
|---|---|
| `dataset_name` | 数据集名字，会进入报告和输出文件名 |
| `source_document` | 说明这套题主要评估哪类客服资料 |
| `language` | 数据集语言 |
| `description` | 数据集用途说明 |
| `evaluation_dimensions` | 人工定义的评估维度 |
| `items` | 评估题目列表 |

## 单条评估案例

示例：

```json
{
  "id": "cs_001",
  "question": "用户签收后发现商品破损，应该怎么处理？",
  "reference_answer": "用户签收后发现商品破损，应在签收后 48 小时内联系客服，并提供订单号、外包装照片、商品破损照片和快递面单照片。客服核验后，可以按规则安排补发、换货或退款。",
  "key_points": [
    "签收后破损需要在 48 小时内反馈",
    "需要提供订单号",
    "需要提供外包装、商品破损和快递面单照片",
    "核验后可补发、换货或退款"
  ],
  "relevant_evidence": [
    {
      "source": "customer_service_faq.md",
      "quote": "签收后发现商品破损，请在 48 小时内联系客服"
    }
  ],
  "difficulty": "easy",
  "question_type": "售后流程",
  "eval_focus": "能否完整回答破损售后处理流程"
}
```

字段说明：

| 字段 | 作用 |
|---|---|
| `id` | 题目唯一 ID，用来定位失败案例 |
| `question` | 实际喂给 RAG 系统的用户问题 |
| `reference_answer` | 人工标准客服答复 |
| `key_points` | 标准答复拆出来的关键处理步骤 |
| `relevant_evidence` | 人工从客服资料中摘出的原文证据 |
| `difficulty` | 难度标签 |
| `question_type` | 题型标签，例如售后流程、订单规则、账号安全 |
| `eval_focus` | 这道题重点考察什么客服能力 |

## 检索评估

检索评估使用：

```text
relevant_evidence
```

每条证据包含：

```json
{
  "source": "customer_service_faq.md",
  "quote": "订单已经发货后，不能直接取消"
}
```

判断召回 chunk 是否命中证据，需要同时满足：

```text
1. chunk 的文件名和 source 一致
2. chunk 内容里包含 quote
```

程序会先做文本归一化，减少空格、换行、标点、全角半角差异带来的影响。

检索会产生两组布尔判断：

```text
context_relevance -> 每个召回片段是否相关
evidence_coverage -> 每条人工证据是否被找回
```

## 检索指标

| 指标 | 含义 | 计算方式 |
|---|---|---|
| `hit_at_k` | Top-K 里是否至少有一个相关片段 | 有相关片段为 1，否则 0 |
| `mrr_at_k` | 第一个相关片段排得是否靠前 | `1 / 第一个相关片段排名` |
| `context_precision` | 召回结果里有多少是真相关 | 相关片段数 / Top-K 片段数 |
| `context_recall` | 人工证据有多少被找回 | 已找回证据数 / 全部人工证据数 |
| `average_precision_at_k` | 相关片段排序质量 | 每次命中时的 Precision 平均 |
| `ndcg_at_k` | 越靠前命中收益越高 | 二元相关性 NDCG |

## 答案评估

答案评估使用：

```text
reference_answer
key_points
```

它评估两件事：

```text
1. 实际客服答案和参考答案整体是否接近
2. 实际客服答案有没有覆盖每个关键步骤
```

当前答案指标：

| 指标 | 含义 |
|---|---|
| `answer_similarity` | 实际答案和参考答案的向量相似度 |
| `rouge_l` | 实际答案和参考答案的最长公共子序列 F1 |
| `key_point_recall` | 人工关键点覆盖率 |
| `key_point_similarities` | 每个关键点和答案片段的最高向量相似度 |
| `key_point_text_coverages` | 每个关键点在答案中的文本顺序覆盖率 |

关键点覆盖规则：

```text
向量相似度 >= 0.65
或者
文本覆盖率 >= 0.75
```

满足任一条件，就认为该关键点被覆盖。

## 可选 Qwen Judge

开启：

```json
"with_judge": true
```

Judge 会把问题、参考答案、关键点、RAG 实际答案和检索上下文交给 `qwen3.7-plus`，返回：

| 字段 | 含义 |
|---|---|
| `correctness` | 实际答案和参考答案是否一致 |
| `faithfulness` | 实际答案是否能被检索上下文支持 |
| `answer_relevancy` | 实际答案是否直接回答问题 |
| `contexts` | 对每个上下文是否相关的判断 |
| `key_points` | 对每个关键点是否覆盖的判断 |
| `overall_reason` | 总体评审理由 |

Judge 属于辅助诊断，不建议单独作为最终结论。

## 可选 RAGAS 与 Langfuse

开启 RAGAS：

```json
"with_ragas": true
```

RAGAS 会把项目评估样本映射为：

| 项目字段 | RAGAS 字段 |
|---|---|
| `question` | `user_input` |
| RAG 实际答案 | `response` |
| 召回 chunk 内容 | `retrieved_contexts` |
| `reference_answer` | `reference` |

默认指标：

| 指标 | 含义 |
|---|---|
| `faithfulness` | 答案是否被检索上下文支持 |
| `response_relevancy` | 答案是否回应用户问题 |
| `context_precision` | 召回上下文中相关内容的排序和占比 |
| `context_recall` | 参考答案所需信息是否被上下文覆盖 |

开启 Langfuse 分数发布：

```json
"publish_to_langfuse": true
```

写入 Langfuse 的是单题 score，不是整份 `details.json` 报告。Langfuse 页面适合做：

```text
查看每次问答 trace
查看单题 deterministic / judge / ragas scores
按低分样本筛选问题
分析分数分布和趋势
从评估分数回到具体 RAG trace 排查
```

本地 JSON/CSV 报告仍然保留，适合评审归档、CI artifact 和版本对比。

## 报告输出

报告默认输出到：

```text
eval/reports/
```

会生成：

```text
xxx-details.json
xxx-summary.csv
```

`details.json` 用来查具体问题：

```text
哪道题没答好
召回了哪些片段
哪些片段相关
哪些人工证据没找回
哪些关键点没覆盖
单题各项分数是多少
Langfuse trace_id 是多少
```

`summary.csv` 用来对比不同版本：

```text
legacy vs llamaindex
top_k=4 vs top_k=6
with_reranker=true vs false
不同 chunk_size
不同客服 prompt
RAGAS 指标平均分变化
```

## 如何解读结果

如果：

```text
hit_at_k = 0
context_recall = 0
```

说明检索没有找对资料，优先看：

```text
客服资料是否入库
chunk_size
chunk_overlap
embedding
top_k
hybrid
reranker
```

如果：

```text
context_recall 很高
key_point_recall 很低
```

说明资料找到了，但答案没答全，优先看：

```text
客服回答 Prompt
上下文组织方式
回答模板
是否需要强制列步骤/条件/边界
```

如果：

```text
确定性 context_recall 很高
RAGAS faithfulness 很低
```

说明模型可能在资料之外扩写、混入了没有证据支持的承诺，优先看：

```text
回答 Prompt 是否要求只基于资料回答
上下文是否包含互相冲突的政策
是否需要在答案中显式引用条件和限制
```

如果：

```text
RAGAS response_relevancy 很低
```

说明答案可能绕开了用户实际问题，优先看：

```text
query rewrite 是否改变了问题意图
召回片段是否主题偏离
客服回答模板是否过度泛化
```

## 当前评估系统边界

适合：

```text
1. 已有人工问题和标准客服答案
2. 能从客服资料中摘出明确 quote
3. 希望比较不同检索配置和生成配置
4. 希望定位问题来自检索还是生成
```

不足：

```text
1. relevant_evidence 依赖人工 quote，标注质量会影响检索分数
2. 检索评估是原文匹配，不会识别语义等价但非原文的证据
3. key_point 覆盖依赖 embedding 和文本覆盖阈值，仍可能有误判
4. Judge 是模型评审，会受模型稳定性和提示词影响
5. RAGAS 是语义评估，会消耗模型调用，也可能受评估模型波动影响
6. Langfuse 负责展示 trace 和 scores，不替代本地归档报告
```

最稳妥的使用方式：

```text
确定性指标用于版本对比
details.json 用于人工复查低分样本
Judge 用于辅助诊断
RAGAS 用于补充语义质量判断
Langfuse 用于在线观察、低分筛选和趋势分析
```
