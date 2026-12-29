## What is an LLM

A large language model (LLM) is a neural network trained on a very large amount of text to predict the next token. A token is a word or a piece of a word. By predicting one token after another, the model can write answers, translate, summarise and produce code.

## Transformer architecture

Most modern LLMs use the transformer architecture, introduced in the 2017 paper Attention Is All You Need. Its main idea is self-attention, which lets each token look at other tokens and decide which of them are important for its meaning.

## Hallucination

A hallucination is an answer that sounds confident but is false or not supported by any source. It happens because an LLM predicts likely text and does not check facts. RAG, lower temperature and asking the model to say when it does not know can reduce hallucinations.

## Temperature

Temperature controls how random the output of an LLM is. A value close to 0 makes the answer focused and repeatable, which suits facts. A higher value makes the answer more varied, which suits creative writing.
