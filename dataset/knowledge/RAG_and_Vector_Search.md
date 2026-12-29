## What is RAG

Retrieval-augmented generation (RAG) means that the system first searches a collection of documents and then gives the best passages to the LLM together with the question. The model answers from those passages, so it can use private or new information without being trained again.

## Embeddings

An embedding is a list of numbers that represents the meaning of a text. Texts with similar meaning have embeddings that are close to each other. Closeness is often measured with cosine similarity.

## Chunking

Chunking means splitting long documents into small passages before creating embeddings. Chunks that are too large contain unrelated text, and chunks that are too small lose context. A small overlap between chunks keeps sentences at the border understandable.

## Vector database

A vector database stores embeddings and quickly finds the ones closest to a query. ChromaDB is an open-source example that can run on a normal computer. It also stores metadata such as the file name, which is used to show sources and to filter results.
