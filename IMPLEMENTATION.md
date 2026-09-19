# Implementation

## 1. Text Loading

The notebook downloads `the-verdict.txt` when it is not already available locally and loads it as the training corpus.

## 2. Tokenization

The project uses the GPT-2 tokenizer from `tiktoken`.

```text
Raw Text → Tokenizer → Token IDs
```

## 3. Dataset Construction

`GPTDatasetV1` creates input-target pairs with a sliding window.

```text
Input  = token[i : i + max_length]
Target = token[i + 1 : i + max_length + 1]
```

The target sequence is shifted by one token, creating the next-token prediction task.

## 4. DataLoader

The dataset is wrapped in PyTorch `DataLoader` objects.

The text is split into training and validation data using a 90/10 split.

## 5. GPT Configuration

The model configuration defines vocabulary size, context length, embedding dimension, number of attention heads, number of Transformer layers, dropout, and QKV bias.

The initial setup uses a GPT-2-style 124M configuration.

## 6. Multi-Head Self-Attention

`MultiHeadAttention` creates query, key, and value projections.

The projections are divided into multiple attention heads.

Scaled dot-product attention is calculated as:

```text
Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V
```

## 7. Causal Masking

A triangular mask prevents each token from attending to future tokens.

Future attention scores are replaced with negative infinity before softmax.

This preserves autoregressive next-token prediction.

## 8. Layer Normalization

A custom `LayerNorm` is implemented with learnable scale and shift parameters.

Normalization is performed across the final embedding dimension.

## 9. GELU

A custom GELU activation is implemented and used by the feed-forward network.

## 10. Feed-Forward Network

Each Transformer block contains:

```text
Linear
  ↓
4 × Embedding Dimension
  ↓
GELU
  ↓
Linear
  ↓
Embedding Dimension
```

## 11. Transformer Block

The block follows this sequence:

```text
Input
 ↓
LayerNorm
 ↓
Multi-Head Attention
 ↓
Dropout
 ↓
Residual Connection
 ↓
LayerNorm
 ↓
Feed-Forward Network
 ↓
Dropout
 ↓
Residual Connection
```

Multiple blocks are stacked in the GPT model.

## 12. GPT Model

`GPTModel` contains:

- Token embeddings
- Positional embeddings
- Embedding dropout
- Transformer blocks
- Final LayerNorm
- Linear vocabulary output head

The output has the form:

```text
(batch_size, sequence_length, vocabulary_size)
```

## 13. Loss

Cross-entropy loss is used for next-token prediction.

The model logits and target IDs are flattened so every token prediction contributes to the loss.

## 14. Training

`train_model_simple` performs:

```text
Zero Gradients
      ↓
Forward Pass
      ↓
Calculate Loss
      ↓
Backpropagation
      ↓
Optimizer Step
      ↓
Track Tokens
```

Training and validation loss are periodically evaluated.

## 15. Text Generation

The generation process repeatedly:

1. Keeps only the supported context length.
2. Runs the model.
3. Takes logits from the final position.
4. Converts them to probabilities.
5. Selects the next token.
6. Appends the token to the sequence.

## 16. Temperature Sampling

Temperature modifies the logits before softmax:

```text
logits / temperature
        ↓
      softmax
        ↓
 probabilities
```

The notebook demonstrates sampling with temperature.

## 17. Top-k Sampling

Top-k sampling keeps only the highest-k logits and suppresses the remaining vocabulary entries.

The notebook demonstrates combining top-k filtering with temperature sampling.

## 18. Checkpointing

The project demonstrates saving model parameters:

```python
torch.save(model.state_dict(), "model.pth")
```

It also saves model and optimizer state dictionaries together so the training state can be restored.

## 19. GPT-2 Pretrained Weights

The notebook downloads GPT-2 124M parameters and constructs a compatible custom GPT model.

For this section the configuration is updated to:

```text
Embedding dimension: 768
Layers: 12
Heads: 12
Context length: 1024
QKV bias: True
```

## 20. Weight Mapping

The custom implementation receives the pretrained parameters through an explicit mapping.

The mapping includes:

```text
wte → token embeddings
wpe → positional embeddings

c_attn → query/key/value projections
c_proj → attention output projection

c_fc → feed-forward input projection
c_proj → feed-forward output projection

ln_1 → first LayerNorm
ln_2 → second LayerNorm

g / b → final LayerNorm

wte → output head
```

Tensor shapes are checked before parameters are assigned.

## 21. End-to-End Flow

```text
Text
 ↓
Tokenization
 ↓
Training Dataset
 ↓
Embeddings
 ↓
Causal Multi-Head Attention
 ↓
Transformer Blocks
 ↓
Language Model Head
 ↓
Next-Token Prediction
 ↓
Text Generation
```

The project then demonstrates loading pretrained GPT-2 124M weights into the same custom architecture and generating text.
