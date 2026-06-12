# 🧠 Dynamic NLP Context Optimizer

## Overview
When building SaaS applications utilizing Large Language Models (LLMs), blindly sending massive chat histories to the API results in extreme token costs, model hallucinations, and API rejection errors. 

This repository contains a lightweight NLP context engineering pipeline. It acts as a middleware interceptor that dynamically calculates token weight using `tiktoken` and truncates historical context to maintain a strict sliding context window before sending the payload to the OpenAI API.

## 🛠️ Architecture & Concepts Applied
* **Context Window Management:** Prevents token-limit overflow by algorithmically preserving the system prompt while pruning the oldest user/assistant interactions.
* **Cost Optimization:** Ensures API payloads never exceed predefined computational budgets.
* **RAG Readiness:** This logic serves as the foundational preprocessing step before injecting Vector Database (e.g., Pinecone/ChromaDB) semantic search results into the prompt.

## 🚀 Tech Stack
* **Language:** Python 3.10+
* **Libraries:** `openai` (v1.0+), `tiktoken` (for precise BPE tokenization)