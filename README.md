# CityCare Hospital - Healthcare RAG Assistant

## Overview
Retrieval-Augmented Generation system for Hospital Documents with Role-Based Access Control (RBAC), Source Citations, Safety Guardrails, and Analytics.

## Features
- 4 PDFs Ingested, 28 Chunks, ChromaDB Vector Store
- Chunking: 1000 chars, Overlap 200
- Embeddings: all-MiniLM-L6-v2 (FREE, Local)
- RBAC: Doctor=All, Admin=Admin+Patient, Patient=Patient Only
- Safety Banner + I_DONT_KNOW for out-of-scope queries
- Source Citations [Document, Page]
- Audit Log + Analytics Dashboard

## How to Run
1. pip install -r requirements.txt
2. python ingest.py
3. streamlit run app.py

## Evaluation
- Accuracy: 70% (7/10 test questions)
- RBAC: 100% Pass - Patient blocked from doctor docs
- Hallucination Test: France question -> I_DONT_KNOW

## Tech Stack
Python, Streamlit, ChromaDB, Sentence-Transformers, pdfplumber