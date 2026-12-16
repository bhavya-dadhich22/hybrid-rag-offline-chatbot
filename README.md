# Hybrid Offline RAG Chatbot

A chatbot that answers questions from a local MySQL knowledge base using open-source language models running on your own machine. No cloud API is called and no data leaves the computer.

Built individually in Python for a Natural Language Processing course (Sep – Nov 2025).

---

## Why I built this

Most chatbots send every question to a cloud-hosted model. That creates three problems:

- **Privacy:** questions and internal documents leave the organization.
- **Ungrounded answers:** a general model answers from its training data, not from your documents, and can state things that are wrong.
- **Internet dependency:** no connection means no chatbot.

This project tests a different approach: retrieve the most relevant record from a local database first, then ask a locally hosted model to answer **from that record**.

---

## What it does

1. **Screens the question.** A regex safety filter blocks unsafe requests (weapons, hacking, violence and similar) before anything else runs.
2. **Finds the most relevant record.** Every record in the knowledge tables is scored with a hybrid of two methods:
   - **Keyword overlap (60%):** shared words between the question and the record, divided by all their words (Jaccard).
   - **TF-IDF cosine similarity (40%):** how close the question and the record are in TF-IDF vector space.
3. **Picks a model for the question type.** Keyword-based routing sends each question to a suitable local model (see table below).
4. **Builds the prompt.** The top record and the recent conversation history go into a prompt that tells the model to answer only from the given context, or to say it cannot answer.
5. **Generates the answer** through the Ollama REST API on localhost.
6. **Saves the conversation** to MySQL so follow-up questions ("What was my first question?") can be answered.
7. **Returns a traceable result:** the answer, the ID of the record used, the model used, the session ID and the response time.

### Model routing

| Question contains | Model | Backup |
|---|---|---|
| code, implement, bug, python, java, c++, error, stack trace | DeepSeek Coder 6.7B | Code Llama 7B Instruct, then Mistral |
| summarize, overview, abstract, brief | Mistral | Llama 3 8B |
| ethics, bias, fairness | Llama 3 8B | Mistral |
| what is, define, explain, framework, model (and everything else) | Mistral | Llama 3 8B |

---

## Architecture

```
User question
     │
     ▼
Regex safety filter ──(blocked)──► returns reason
     │
     ▼
Hybrid retrieval from MySQL
(0.6 × keyword overlap + 0.4 × TF-IDF cosine)
     │
     ▼
Keyword-based model routing
     │
     ▼
Prompt = recent chat history + question + top record
     │
     ▼
Local LLM via Ollama (localhost:11434)
     │
     ▼
Save messages to MySQL ──► return answer, source record ID, model, response time
```

---

## Key features

- **Fully offline:** retrieval, storage and generation all run on the local machine.
- **Hybrid retrieval:** combines exact word matching with TF-IDF similarity, so a record can rank well through either signal.
- **Question-aware model routing:** coding questions go to a code model, and general questions go to general models, each with a backup.
- **Grounding prompt:** the model is told to answer only from the retrieved record.
- **Session memory:** messages are stored per session in MySQL, and the most recent history (up to 6,000 words) is included in the prompt.
- **Safety filter:** regex rules block unsafe requests before retrieval. It can be turned on or off through a config table.
- **Config in the database:** the safety filter setting and the TF-IDF vocabulary size (default 1,000) are read from a `system_meta` table.
- **Traceable answers:** each response reports the record it used and the model that answered.

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.12 |
| Retrieval | scikit-learn (TfidfVectorizer, cosine_similarity), pandas, NumPy |
| Database | MySQL, SQLAlchemy, mysql-connector-python |
| Local LLMs | Ollama: DeepSeek Coder 6.7B, Code Llama 7B Instruct, Mistral, Llama 3 8B |
| Environment | Jupyter Notebook |

---

## Example response

A real response from the notebook (answer shortened):

```json
{
  "query": "What is Python?",
  "status": "success",
  "answer": "Python is an interpreted, high-level, general-purpose programming language that's easy to learn. Created by Guido van Rossum and first released in 1991 ...",
  "chunk_used": "chunks_df_0_joined",
  "model": "deepseek-coder:6.7b",
  "session_id": "127.0.0.1_lab01",
  "time": 194.04
}
```

This one response shows two of the limitations listed below. The retrieved record only says *"Python is a high-level programming language used for data science and web dev."*, yet the model added facts that are not in it (Guido van Rossum, 1991). And the question went to the code model because it contains the word "python".

A blocked request returns `"status": "blocked"` with the matching rule as the reason. If the knowledge base is empty, it returns `"status": "fail"`.

---

## How to run

**1. Install Python packages**

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn sqlalchemy mysql-connector-python requests jupyter
```

**2. Install Ollama and download the models**

```bash
ollama pull mistral
ollama pull llama3:8b
ollama pull deepseek-coder:6.7b
ollama pull codellama:7b-instruct
```

Ollama must be running on `localhost:11434`.

**3. Set up MySQL**

Create a database named `hybrid_rag_db` containing:

- one or more knowledge tables with text columns (`chunks_df` and `bhavya` in this project); every text column in a row is joined into one searchable record
- `chat_messages` (session_id, sender, message, created_at)
- `active_sessions` (session_id, ip_address, socket_id)
- `system_meta` (config_key, config_value), optional, for `guard_enabled` and `tfidf_max_features`

**4. Set the database connection**

```bash
export DB_URI="mysql+mysqlconnector://<user>:<password>@127.0.0.1:3306/hybrid_rag_db"
```

**5. Run the notebook**

Open `main.ipynb` and run all cells. The last cell sends sample questions and prints each JSON response.

---

## What I learned and would improve

- **Plan for a model not being available.** An early version routed questions to very large models (Llama 3 70B, Gemma 3 27B), and a summary question came back with no answer. The current version uses 7–8B models, gives every route a backup model, and checks whether Ollama's response succeeded before using it.
- **A prompt alone does not keep a model grounded.** Even when told to use only *exact* words from the context, models added general knowledge (see the example response). Next step: a check that the answer actually comes from the retrieved record.
- **Response time on a laptop.** On a MacBook Air, answers took about 1.5 to 3 minutes, mostly from loading each 4 GB model and from long chat history in the prompt. Keeping one model loaded and sending less history would cut this down.
- **Retrieval needs a minimum score.** The top record is always used, even when it barely matches. A score threshold would let the chatbot say "not in the knowledge base" instead.
- **Keyword routing is brittle.** Plain substring matching means a general question that mentions "Python" goes to the code model. Word-boundary matching or a small classifier would route more accurately.
- **Model availability should be checked live.** The list of available models is hard-coded. Reading it from Ollama's API would avoid calling a model that isn't installed.
- **Scale.** The knowledge base is small sample data. Testing on a larger document set, and measuring retrieval quality, is the next step.

---

## Author

**Bhavya Dadhich** · [LinkedIn](https://www.linkedin.com/in/bhavya-dadhich/) · [GitHub](https://github.com/bhavya-dadhich22)
