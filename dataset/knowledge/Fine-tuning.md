## What is fine-tuning

Fine-tuning continues the training of a pretrained model on a smaller dataset so that it learns a specific behaviour, style or output format. It is best for teaching how to answer. RAG is better for facts that change, because documents can be updated without training.

## LoRA

LoRA (Low-Rank Adaptation) is an efficient fine-tuning method. The original weights stay frozen and only small extra matrices are trained. This needs much less memory, so a small model can be fine-tuned on one GPU, and the saved adapter file is small.

## Quantization

Quantization stores the weights of a model with fewer bits, for example 8 bits instead of 16. The model file becomes smaller and it can run on ordinary computers, usually with a small loss of quality. GGUF is a file format used for quantized models by llama.cpp and Ollama.
