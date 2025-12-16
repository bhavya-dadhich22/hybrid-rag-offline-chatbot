# Hybrid Offline RAG Chatbot

## Overview
This project implements a Hybrid Retrieval-Augmented Generation (RAG) chatbot designed to reduce hallucinations in large language models while ensuring data privacy and offline usability. The system retrieves verified information from a local database and generates responses using locally hosted open-source LLMs.

## Problem Statement
Most modern chatbots rely on cloud-based LLM APIs trained on generic data. This often leads to:
- Hallucinated or factually incorrect responses
- Dependency on internet connectivity
- Privacy and data security concerns in enterprise environments

## Solution
To address these issues, this project combines traditional information retrieval techniques with offline large language models:
- Relevant information is retrieved from a local MySQL knowledge base
- Responses are generated using locally hosted LLMs via Ollama
- The system operates fully offline, ensuring accuracy, privacy, and reliability

## Architecture
1. User query is processed
2. Relevant documents are retrieved using TF-IDF and cosine similarity
3. Retrieved context is passed to a local LLM (Mistral / DeepSeek)
4. Safety filters and session memory are applied
5. Final response is generated

## Key Features
- Offline Retrieval-Augmented Generation (RAG)
- TF-IDF + cosine similarity for information retrieval
- Local MySQL knowledge base
- Local open-source LLMs via Ollama
- Regex-based safety filtering
- Session-based memory for multi-turn conversations
- Privacy-preserving and explainable design

## Tech Stack
- Python
- Natural Language Processing (NLP)
- TF-IDF, Cosine Similarity
- MySQL
- Ollama (Mistral, DeepSeek)
- Jupyter Notebook

## Use Cases
- Academic knowledge assistants
- Enterprise internal documentation search
- Privacy-sensitive or offline environments
- Explainable AI-based information systems

## How to Run
1. Install required Python dependencies
2. Set up the local MySQL database with knowledge data
3. Install and run Ollama with a supported LLM
4. Execute the notebook to start the chatbot

## Notes
This project was developed as part of an academic NLP course and focuses on practical, privacy-preserving AI system design rather than cloud-based deployment.
