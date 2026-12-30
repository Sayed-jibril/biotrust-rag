<div align="center">

# BioTrust-RAG
### Biomedical Retrieval-Augmented Generation Reliability & Abstention Benchmark

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![FAISS](https://img.shields.io/badge/FAISS-0467DF?style=for-the-badge&logo=meta&logoColor=white)

</div>

---

### Overview

**BioTrust-RAG** investigates a critical clinical AI question: what happens when retrieved evidence in a biomedical RAG pipeline is well-aligned, noisy, contradictory, or deliberately misaligned with the query?

Using controlled corpus-swap experiments across **PubMedQA** and **MedMCQA**, this benchmark compares dense, sparse, and biomedical retrievers (**FAISS**, **BM25**, **MedCPT**) paired with open-weight language models (**FLAN-T5**, **Mistral**, **BioMistral**), and evaluates faithfulness using **NLI entailment**, **BERTScore**, **ROUGE-L**, **bootstrap confidence intervals**, **leakage checks**, and **conformal prediction** for principled abstention.

---

### System Architecture

<div align="center">
  <img src="./assets/architecture.svg?v=2" alt="BioTrust-RAG Evaluation Pipeline" width="100%" />
</div>

---

### Repository Structure

```text
biotrust-rag/
├── config.py           # Experiment, retriever, model, and evaluation configuration
├── corpus.py           # Corpus loading, indexing, and controlled corpus-swap routines
├── pipeline.py         # End-to-end RAG retrieval, generation, and scoring pipeline
├── main.py             # CLI entrypoint for running benchmark suites
├── requirements.txt    # Python dependencies
└── biotrust_results/   # Saved evaluation outputs and metric artifacts
```

---

### Quick Start

```bash
git clone https://github.com/Sayed-jibril/biotrust-rag.git
cd biotrust-rag
pip install -r requirements.txt
python main.py
```

---

### Key Research Capabilities

- **Controlled Corpus-Swap Testing:** Evaluates model robustness under aligned, noisy, contradictory, and missing evidence conditions.
- **Multi-Retriever Comparison:** Benchmarks lexical (`BM25`), general dense (`FAISS`), and domain-pretrained (`MedCPT`) retrieval pipelines.
- **Statistical & Uncertainty Rigour:** Computes bootstrap confidence intervals, leakage diagnostics, NLI faithfulness, and conformal prediction abstention thresholds.
