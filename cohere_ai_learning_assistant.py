# COHERE AI LEARNING ASSISTANT
# A chatbot that answers AI/ML questions and cites sources

import os
import sys

import cohere

print("=== AI LEARNING ASSISTANT ===")
print("Ask me anything about AI, machine learning, or infrastructure.\n")

# Initialize Cohere (the key is read from the environment, never hard-coded)
api_key = os.environ.get("COHERE_API_KEY")
if not api_key:
    sys.exit("Set the COHERE_API_KEY environment variable first (see README).")
co = cohere.ClientV2(api_key=api_key)

# Knowledge base (your "documents")
knowledge_base = {
    "transformers": "Transformers are neural network architectures that use attention mechanisms to process sequences of data. They were introduced in 2017 and revolutionized natural language processing. Key components include embeddings, multi-head attention, and feed-forward networks. Transformers power models like BERT, GPT, and modern LLMs.",

    "neural_networks": "Neural networks are computational models inspired by biological neurons. They consist of layers of interconnected nodes that learn patterns from data. Training involves forward propagation (computing predictions) and backpropagation (adjusting weights). Deep learning uses many layers to learn complex representations.",

    "data_quality": "Data quality is critical for ML success. Poor quality data leads to poor model performance. Key aspects include: accuracy (correct values), completeness (no missing data), consistency (uniform formats), and timeliness (current data). The saying 'garbage in, garbage out' applies perfectly to machine learning.",

    "llms": "Large Language Models (LLMs) are neural networks trained on vast amounts of text data to understand and generate human-like language. Examples include GPT, Claude, and Cohere Command. LLMs use transformer architecture and can perform tasks like translation, summarization, and question answering. They power modern AI assistants and chatbots.",

    "gradient_descent": "Gradient descent is an optimization algorithm used to train neural networks. It works by computing the gradient (direction of steepest increase) of the loss function with respect to model weights. The algorithm then updates weights in the opposite direction to minimize loss. Variants include stochastic gradient descent (SGD) and Adam optimizer.",

    "attention_mechanisms": "Attention mechanisms allow neural networks to focus on relevant parts of input data. In transformers, attention computes a weighted sum of input values based on their relevance to a query. Multi-head attention applies this mechanism multiple times in parallel. Self-attention relates different positions in a sequence to understand relationships.",

    "retrieval_augmented_generation": "Retrieval Augmented Generation (RAG) combines document retrieval with text generation. When answering a question, RAG first retrieves relevant documents from a knowledge base, then uses those documents as context to generate accurate answers. This approach improves accuracy and allows models to cite sources, reducing hallucination.",

    "infrastructure": "AI infrastructure requires robust computing resources including GPUs/TPUs for training, sufficient RAM for data processing, reliable networking, and scalable storage. System administrators play a crucial role in ensuring infrastructure can handle AI workloads. Cloud platforms like AWS, GCP, and Azure provide managed AI infrastructure.",

    "embeddings": "Embeddings convert text or images into numerical vectors that capture semantic meaning. Word embeddings like Word2Vec represent words in high-dimensional space where similar words are close together. Models like BERT generate contextual embeddings. Embeddings are fundamental to semantic search and similarity matching.",

    "fine_tuning": "Fine-tuning adapts a pre-trained model to specific tasks or domains. Instead of training from scratch, you start with weights learned from large datasets and adjust them for your use case. This is efficient and effective, especially with limited data. Fine-tuning enables domain-specific AI applications.",

    "overfitting": "Overfitting occurs when a model learns the training data too well, including its noise and quirks, and performs poorly on new data. Signs include high training accuracy but low test accuracy. Prevention techniques include regularization, early stopping, dropout, and cross-validation.",

    "backpropagation": "Backpropagation is the algorithm that trains neural networks by computing gradients of the loss function with respect to weights. It works backwards through the network, using the chain rule to calculate how much each weight contributes to the error. This enables efficient weight updates during training.",

    "supervised_learning": "Supervised learning is a machine learning paradigm where models learn from labeled data. Each training example consists of input features and correct output labels. The model learns to map inputs to outputs by minimizing prediction error. Common applications include classification and regression tasks.",

    "unsupervised_learning": "Unsupervised learning finds patterns in unlabeled data without predefined categories. Clustering groups similar data points together. Dimensionality reduction compresses data while preserving important information. Unsupervised learning is useful for exploratory analysis and feature discovery.",

    "model_evaluation": "Model evaluation measures how well a trained model performs. Metrics vary by task: for classification, use accuracy, precision, recall, F1-score. For regression, use mean squared error (MSE) or R-squared. Cross-validation estimates generalization performance. Confusion matrices visualize classification performance.",
}


# Function to find relevant documents
def find_relevant_docs(query, top_n=3):
    """Use semantic search to find relevant knowledge base entries"""
    docs = list(knowledge_base.values())
    doc_titles = list(knowledge_base.keys())

    # Rerank documents by relevance to query
    response = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=docs,
        top_n=top_n,
    )

    relevant_docs = []
    for result in response.results:
        idx = result.index
        title = doc_titles[idx]
        content = docs[idx]
        score = result.relevance_score
        relevant_docs.append((title, content, score))

    return relevant_docs


# Function to generate answer with citations
def answer_question(question):
    """Generate an answer using relevant documents as context"""

    # Find relevant documents
    relevant_docs = find_relevant_docs(question, top_n=3)

    # Build context from relevant docs
    context = "Relevant knowledge:\n"
    citations = {}
    for i, (title, content, score) in enumerate(relevant_docs, 1):
        context += f"\n[{i}] {title.upper()}: {content}\n"
        citations[i] = title

    # Generate answer using context
    prompt = f"""You are an AI learning assistant. Answer the following question using the provided knowledge base.
Cite your sources by referencing the bracketed numbers [1], [2], etc.

Knowledge base:
{context}

Question: {question}

Answer:"""

    response = co.chat(
        model="command-r-plus-08-2024",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        max_tokens=300,
    )

    answer = response.message.content[0].text

    return answer, citations, relevant_docs


# Main loop
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if question.lower() == "exit":
        print("Goodbye!")
        break

    if not question:
        continue

    print("\nAssistant: Thinking...\n")

    # Get answer with citations
    answer, citations, relevant_docs = answer_question(question)

    print(answer)

    # Show relevance scores
    print("\n--- Sources Used ---")
    for i, (title, _, score) in enumerate(relevant_docs, 1):
        print(f"[{i}] {title.capitalize()} (relevance: {score:.2%})")

    print("\n")
