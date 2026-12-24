# An Explanation Is All You Need: The Transformer Decoded

<p align="center">
  <img src="resources/header.png" width="400" title="This is what u need">
</p>

## What is this project?

- A from-scratch PyTorch implementation of the Transformer from the paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017).
- Built for learning: every component has detailed comments explaining what it does and why.
- Explains terms that are often confusing, such as `d_k` vs `d_v`, masking and scaling.
- Everything lives in one file: [model.py](model.py).

## How it is built

The model is built step by step, one block at a time, all inside `model.py`:

1. **Input Embeddings** (`InputEmbeddings`): turn token ids into vectors, scaled by √d_model.
2. **Positional Encoding** (`PositionalEmbeddings`): add sine/cosine signals so the model knows word order.
3. **Layer Normalization** (`LayerNormalization`): keep activations stable during training.
4. **Feed-Forward Network** (`FeedForwardBlock`): two linear layers with ReLU, applied to each position.
5. **Multi-Head Attention** (`MultiHeadAttentionBlock`): scaled dot-product attention split across several heads, with masking.
6. **Residual Connection** (`ResidualConnection`): add the input back after each sub-layer, plus normalization and dropout.
7. **Encoder** (`EncoderBlock`, `Encoder`): a stack of self-attention + feed-forward blocks.
8. **Decoder** (`DecoderBlock`, `Decoder`): a stack of masked self-attention, cross-attention and feed-forward blocks.
9. **Output Layer** (`LastLinear`): project decoder output to vocabulary size.
10. **Full Transformer** (`Transformer`, `build_transformer_model`): put all the parts together and initialize weights with Xavier uniform.

The `resources/` folder has diagrams for the main parts (embeddings, positional encoding, Q/K/V, attention, masking, multi-head attention, output head).

## How to run

- Requirements: Python 3 and PyTorch (`pip install torch`).
- Run the demo, which builds a model and prints its structure:

```bash
python model.py
```

- Or use it in your own code:

```python
from model import build_transformer_model

model = build_transformer_model(
    src_vocab_size=10000, tgt_vocab_size=10000,
    src_seq_len=128, tgt_seq_len=128,
)
```

## What you need to know first

- Basic PyTorch: `nn.Module`, tensors and tensor shapes.
- Basic deep learning: linear layers, embeddings, dropout.
