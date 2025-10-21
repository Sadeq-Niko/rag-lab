# 🧠 RAG Lab – Retrieval-Augmented Generation Implementations

A hands-on lab for experimenting with **RAG architectures** focusing on **retrieval**, **hybrid search**, **hierarchical reranking**, and **graph-based RAG**.

## 🏗️ Project Structure
- `src/retrievers/`: Dense, sparse, hybrid, graph retrievers
- `src/pipelines/`: Classic, hierarchical, agentic RAG pipelines
- `src/generators/`: OpenAI, HF, CoT generators
- `src/evaluation/`: RAGAS, Trulens, custom metrics
- `configs/`: Configurations for experiments
- `notebooks/`: Interactive exploration

## 🚀 Getting Started
```bash
pip install -r requirements.txt
python src/cli/run_experiment.py --config configs/dense.yaml
```

## 📊 Goals

1. Implement and compare various retrieval methods.

2. Evaluate retrieval quality and generation accuracy.

3. Experiment with query reformulation, hybrid, and graph retrieval.
