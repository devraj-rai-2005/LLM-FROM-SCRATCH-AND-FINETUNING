# GPT From Scratch — Transformer Language Model

A from-scratch implementation of a GPT-style decoder-only language model using PyTorch.

## Overview

This project implements the core components of a GPT-style LLM without relying on a high-level Transformer implementation. The notebook covers tokenization, dataset preparation, causal multi-head self-attention, Transformer blocks, training, text generation, checkpointing, and loading GPT-2 124M pretrained weights.

## Features

- GPT-2 BPE tokenization with `tiktoken`
- Sliding-window language-model dataset
- PyTorch `Dataset` and `DataLoader`
- Token and positional embeddings
- Causal multi-head self-attention
- Causal attention masking
- Custom LayerNorm
- GELU activation
- Feed-forward network
- Transformer blocks and residual connections
- GPT-style decoder-only architecture
- Cross-entropy language-model loss
- Training and validation evaluation
- Greedy text generation
- Temperature sampling
- Top-k sampling
- Model and optimizer checkpointing
- GPT-2 124M pretrained-weight loading

## Architecture

```text
Input Text
   ↓
GPT-2 Tokenizer
   ↓
Token IDs
   ↓
Token + Positional Embeddings
   ↓
Transformer Blocks
   ├── LayerNorm
   ├── Multi-Head Self-Attention
   │     └── Causal Mask
   ├── Residual Connection
   ├── LayerNorm
   ├── Feed-Forward Network
   │     └── GELU
   └── Residual Connection
   ↓
Final LayerNorm
   ↓
Linear Output Head
   ↓
Vocabulary Logits
   ↓
Next-Token Prediction
```

## Model Configuration

The initial GPT-style configuration used in the notebook:

| Parameter | Value |
|---|---:|
| Vocabulary size | 50,257 |
| Embedding dimension | 768 |
| Attention heads | 12 |
| Transformer layers | 12 |
| Context length | 256 |
| Dropout | 0.1 |
| QKV bias | False |

For GPT-2 pretrained-weight compatibility, the notebook later uses a 1024-token context length and enables QKV bias.

## Training

The notebook includes a complete training loop using:

- AdamW
- Cross-entropy loss
- Training/validation loss evaluation
- Configurable evaluation frequency
- Token tracking
- Sample generation

The demonstrated training configuration uses one epoch and an AdamW learning rate of `0.0004`.

## Text Generation

The project implements both greedy generation and sampling-based generation.

Sampling supports:

- Temperature
- Top-k filtering
- Multinomial sampling
- Optional EOS stopping

## Pretrained GPT-2 Weights

The notebook constructs a GPT-2-compatible version of the custom model and loads GPT-2 124M pretrained parameters.

The mapping covers embeddings, attention projections, feed-forward layers, LayerNorm parameters, and the output head.

## Project Structure

```text
.
├── LLM_From_Scratch.ipynb
├── README.md
├── IMPLEMENTATION.md
└── requirements.txt
```

The main implementation is currently contained in the Jupyter notebook.

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
jupyter notebook
```

Open the notebook and execute the cells in order.

The notebook downloads the training text when it is not already available and downloads GPT-2 pretrained parameters for the pretrained-weight section.

## Learning Objectives

This project is intended to build a practical understanding of:

1. How text becomes token IDs.
2. How next-token training sequences are created.
3. How causal self-attention works.
4. Why causal masking is required.
5. How Transformer blocks are composed.
6. How residual connections and normalization are used.
7. How next-token prediction is trained.
8. How autoregressive generation works.
9. How temperature and top-k affect decoding.
10. How pretrained GPT-2 parameters can be mapped into a custom implementation.

## Scope

This is an educational implementation focused on understanding GPT and Transformer internals. It is not presented as a production-scale LLM training system.

## Reference

The implementation follows concepts and code patterns from Sebastian Raschka's *Build a Large Language Model (From Scratch)*.

## License

Add the license you want to use for this repository.
