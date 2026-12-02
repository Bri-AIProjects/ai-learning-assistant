# AI Learning Assistant

A small command-line chatbot that answers AI and machine learning questions using the Cohere API. It looks up the most relevant entries in a built-in knowledge base, answers from them, and shows which sources it used.

This is a learning project: it was built to get hands-on with Cohere's Rerank and Chat endpoints and a simple retrieval-augmented generation (RAG) pattern.

## What it does

1. You type a question.
2. **Rerank** (`rerank-english-v3.0`) scores the knowledge base entries against your question and picks the top 3.
3. **Chat** (`command-r-plus-08-2024`) writes an answer from those 3 entries, citing them as [1], [2], [3].
4. The script prints the answer, then the sources used with their relevance scores.

## Knowledge base

15 short entries held in the script itself: transformers, neural networks, data quality, LLMs, gradient descent, attention mechanisms, retrieval-augmented generation, infrastructure, embeddings, fine-tuning, overfitting, backpropagation, supervised learning, unsupervised learning and model evaluation.

To add a topic, add a new key and text to the `knowledge_base` dictionary.

## Setup

You need Python 3 and a Cohere API key (from the Cohere dashboard).

```bash
pip install cohere
export COHERE_API_KEY="your-key-here"     # Linux / macOS / WSL
# PowerShell: $env:COHERE_API_KEY="your-key-here"

python cohere_ai_learning_assistant.py
```

The key is read from the `COHERE_API_KEY` environment variable. Never paste a key into the code or commit it to GitHub.

## Usage

```
You: <your question>

Assistant: <answer citing [1], [2], [3]>

--- Sources Used ---
[1] <topic> (relevance: xx%)
...
```

Type `exit` to quit.

## Limitations

- The knowledge base is fixed and small, so questions outside those 15 topics get weak answers.
- Each question is answered on its own, with no conversation memory.
- Answers are capped at 300 tokens.
- Citations are produced by prompting the model to reference the numbered sources, not by Cohere's built-in citation feature.
- There is no error handling for network or API failures.

## Possible next steps

- Load the knowledge base from text files instead of the script.
- Use Cohere Embed for retrieval instead of Rerank over the full list.
- Add chat history and error handling.

## Author

Brian O'Mara, [LinkedIn](https://www.linkedin.com/in/brian-o-mara-680918a3/)
