import torch
import torch.nn as nn
import math


"""
================================================================================
INPUT EMBEDDINGS (Section 3.4 of "Attention Is All You Need")
================================================================================

WHAT ARE EMBEDDINGS?
--------------------
Words are discrete symbols (like "cat", "dog", "transformer"). Neural networks
work with continuous numbers. Embeddings bridge this gap by mapping each word
to a dense vector of real numbers.

    "cat"  -> [0.2, -0.5, 0.8, ..., 0.1]   (d_model numbers)
    "dog"  -> [0.3, -0.4, 0.7, ..., 0.2]   (d_model numbers)

KEY INSIGHT: Similar words end up with similar vectors! The model learns these
representations during training, capturing semantic relationships.

WHY SCALE BY sqrt(d_model)?
---------------------------
This is a subtle but important detail (Vaswani et al., 2017, Section 3.4):

1. Embedding vectors are initialized with variance ~1
2. Positional encodings (added later) have values in range [-1, 1]
3. If d_model=512, embedding values are small (~1/sqrt(512) ~ 0.044 per dimension)
4. Scaling by sqrt(512) ~ 22.6 makes embeddings and positional encodings comparable

Without scaling, positional information would dominate word meaning!

TENSOR SHAPES:
--------------
    Input:  [batch_size, seq_len] - indices of words in vocabulary
    Output: [batch_size, seq_len, d_model] - dense vector per word
"""
class InputEmbeddings(nn.Module):

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        # nn.Embedding is essentially a lookup table: vocab_size rows, d_model columns
        # Each row is the learned vector representation for one vocabulary token
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,  # How many unique tokens can we represent?
            embedding_dim=d_model       # How many dimensions per token vector?
        )

    def forward(self, x):
        # x contains token indices: [batch_size, seq_len]
        # self.embedding(x) looks up each index -> [batch_size, seq_len, d_model]
        # We scale by sqrt(d_model) to balance with positional encodings (see above)
        return self.embedding(x) * math.sqrt(self.d_model)


"""
================================================================================
POSITIONAL ENCODINGS (Section 3.5 of "Attention Is All You Need")
================================================================================

THE PROBLEM: WHY DO WE NEED POSITION INFORMATION?
-------------------------------------------------
Unlike RNNs that process words sequentially, attention treats input as a SET:
    "The cat sat on the mat" and "mat the on sat cat the"
would produce IDENTICAL attention patterns without position info!

THE SOLUTION: SINUSOIDAL POSITIONAL ENCODING
--------------------------------------------
The authors encode position using sine and cosine functions at different frequencies:

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))    <- even dimensions
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))    <- odd dimensions

Where:
    - pos = position in sequence (0, 1, 2, ..., seq_len-1)
    - i = dimension pair index (0, 1, 2, ..., d_model/2 - 1)

VISUAL INTUITION - LIKE BINARY COUNTING BUT SMOOTH:
---------------------------------------------------
Think of how binary numbers work:
    Position 0: 0 0 0 0    Position 1: 0 0 0 1    Position 2: 0 0 1 0

Now imagine replacing 0/1 with smooth waves at different frequencies:
    - Rightmost bit (low dims): changes every position -> HIGH frequency wave
    - Leftmost bit (high dims): changes slowly -> LOW frequency wave

Each position gets a unique "fingerprint" - a pattern across all dimensions.

WHY SINUSOIDS? THREE KEY PROPERTIES:
------------------------------------
1. BOUNDED: sin/cos always in [-1, 1] - stable, won't explode during training

2. UNIQUE: Each position has a distinct pattern (infinite positions possible!)

3. LEARNABLE RELATIVE POSITIONS (the key insight!):
   For any offset k: PE(pos+k) = PE(pos) x [rotation matrix based on k]

   This works because of trig identities:
       sin(a+b) = sin(a)cos(b) + cos(a)sin(b)
       cos(a+b) = cos(a)cos(b) - sin(a)sin(b)

   So the model can learn "attend to 3 positions ago" with simple linear ops!

THE div_term TRICK (NUMERICAL STABILITY):
-----------------------------------------
We want: 1 / 10000^(2i/d_model)

Direct computation can overflow. Instead we use log-space:
    exp(-2i * log(10000) / d_model) = 1 / 10000^(2i/d_model)

TENSOR SHAPES:
--------------
    pe:     [1, seq_len, d_model] - precomputed, batch dim for broadcasting
    Input:  [batch_size, seq_len, d_model]
    Output: [batch_size, seq_len, d_model] - embeddings with position info added
"""
class PositionalEmbeddings(nn.Module):

    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.dropout = nn.Dropout(dropout)

        # Create the positional encoding matrix: [seq_len, d_model]
        pe = torch.zeros(seq_len, d_model)

        # Position indices as column vector: [seq_len, 1]
        # unsqueeze(1) enables broadcasting with div_term
        position = torch.arange(start=0, end=seq_len, dtype=torch.float).unsqueeze(1)

        # Compute wavelengths for each dimension pair
        # arange(0, d_model, 2) = [0, 2, 4, ...] - the even dimension indices
        # This gives us 1/10000^(2i/d_model) for each i
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # Apply the formulas - broadcasting does the magic:
        # [seq_len, 1] * [d_model/2] -> [seq_len, d_model/2]
        pe[:, 0::2] = torch.sin(position * div_term)  # Even indices: 0, 2, 4, ...
        pe[:, 1::2] = torch.cos(position * div_term)  # Odd indices: 1, 3, 5, ...

        # Add batch dimension: [seq_len, d_model] -> [1, seq_len, d_model]
        pe = pe.unsqueeze(0)

        # register_buffer: saves with model but NOT a learnable parameter
        # - Included in state_dict (survives save/load)
        # - Moves to GPU with model.to(device)
        # - NOT updated by optimizer (these are fixed!)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [batch_size, seq_len, d_model] - the word embeddings
        # pe: [1, seq_len, d_model] - broadcasts across batch
        #
        # Slice pe[:, :x.shape[1], :] handles variable-length sequences
        # requires_grad_(False) ensures no gradients flow through positions
        x = x + (self.pe[:, :x.shape[1], :]).requires_grad_(False)

        # Dropout on the combined representation provides regularization
        return self.dropout(x)


"""
================================================================================
LAYER NORMALIZATION (Section 5.1, used throughout the architecture)
================================================================================

WHAT IS LAYER NORMALIZATION?
----------------------------
Normalization stabilizes training by ensuring activations don't explode or vanish.
Layer Norm normalizes across the FEATURE dimension (d_model) for each position.

For input x of shape [batch, seq_len, d_model]:
    - Compute mean and std across d_model dimension (the last dim)
    - Normalize: (x - mean) / std
    - Scale and shift with learnable parameters (alpha, bias)

LAYER NORM vs BATCH NORM - WHY LAYER NORM FOR TRANSFORMERS?
-----------------------------------------------------------
Batch Norm: normalizes across the BATCH dimension
    - Problem: In sequences, different positions have different statistics
    - Problem: At inference, batch size might be 1

Layer Norm: normalizes across the FEATURE dimension
    - Each token is normalized independently
    - Works the same at training and inference
    - No dependency on batch size

VISUAL COMPARISON:
------------------
    Input: [batch_size, seq_len, d_model]

    Batch Norm: normalize across batch (vertical slices)
        batch 0: [x x x x x]
        batch 1: [x x x x x]  <- compute mean/std across these
        batch 2: [x x x x x]

    Layer Norm: normalize across features (horizontal slices)
        [x x x x x] <- compute mean/std across these d_model features
                       for EACH position in EACH batch independently

THE FORMULA:
------------
    LayerNorm(x) = alpha * (x - mean) / (std + eps) + bias

    - alpha (gamma): learnable scale parameter, initialized to 1
    - bias (beta): learnable shift parameter, initialized to 0
    - eps: small constant (1e-6) to prevent division by zero

TENSOR SHAPES:
--------------
    Input:  [batch_size, seq_len, d_model]
    Output: [batch_size, seq_len, d_model] (same shape, normalized values)
"""
class LayerNormalization(nn.Module):

    def __init__(self, eps: float = 10 ** -6):
        super().__init__()
        self.eps = eps
        # Learnable parameters that allow the model to undo normalization if needed
        # Alpha (scale): initialized to 1 - can amplify or reduce normalized values
        # Bias (shift): initialized to 0 - can shift the distribution
        self.alpha = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Compute statistics across the last dimension (d_model)
        # keepdim=True maintains shape for broadcasting: [batch, seq, 1]
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)

        # Normalize, then scale and shift
        # The eps prevents division by zero when std is very small
        return self.alpha * (x - mean) / (std + self.eps) + self.bias


"""
================================================================================
POSITION-WISE FEED-FORWARD NETWORK (Section 3.3 of the paper)
================================================================================

WHAT IS THIS?
-------------
Despite the fancy name, this is just a simple 2-layer neural network (MLP)!
It's applied to each position INDEPENDENTLY and IDENTICALLY.

    FFN(x) = ReLU(x * W1 + b1) * W2 + b2

Or in PyTorch: Linear -> ReLU -> Dropout -> Linear

WHY "POSITION-WISE"?
--------------------
The same network is applied to every position in the sequence separately:

    Position 0: [embed_0] -> FFN -> [output_0]
    Position 1: [embed_1] -> FFN -> [output_1]
    Position 2: [embed_2] -> FFN -> [output_2]
    ...

Each position goes through the SAME weights (parameter sharing across positions).

THE ROLE IN THE TRANSFORMER:
----------------------------
Attention lets tokens COMMUNICATE with each other (mixing information).
FFN lets each token PROCESS its information independently (computation).

Think of it as:
    - Attention = "gather information from other tokens"
    - FFN = "think about what I've gathered"

DIMENSIONALITY:
---------------
    d_model -> d_ff -> d_model

The hidden dimension d_ff is typically 4x larger than d_model:
    - d_model = 512 -> d_ff = 2048 (in the original paper)

This expansion creates a "bottleneck" that helps the model learn richer
representations - compress information, then expand it back.

WHY ReLU?
---------
ReLU (Rectified Linear Unit): max(0, x)
    - Introduces non-linearity (without it, stacked layers = one linear layer)
    - Computationally efficient
    - Works well empirically
    (Note: Modern transformers often use GELU or SwiGLU instead)

TENSOR SHAPES:
--------------
    Input:  [batch_size, seq_len, d_model]  (e.g., 32, 100, 512)
    After Linear1: [batch_size, seq_len, d_ff]  (e.g., 32, 100, 2048)
    Output: [batch_size, seq_len, d_model]  (e.g., 32, 100, 512)
"""
class FeedForwardBlock(nn.Module):

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        # First linear layer: expand from d_model to d_ff
        # This is W1 and b1 from the paper's formula
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        # Second linear layer: compress back from d_ff to d_model
        # This is W2 and b2 from the paper's formula
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # The full computation: Linear -> ReLU -> Dropout -> Linear
        # x: [batch, seq_len, d_model]
        # After linear1: [batch, seq_len, d_ff]
        # After linear2: [batch, seq_len, d_model]
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))


"""
================================================================================
MULTI-HEAD ATTENTION (Section 3.2 - The Heart of the Transformer!)
================================================================================

THE BIG PICTURE: WHAT IS ATTENTION?
-----------------------------------
Attention answers: "For each word, which OTHER words should I focus on?"

Example: "The cat sat on the mat because it was tired"
    - What does "it" refer to? Attention learns to focus on "cat"!

THE ATTENTION FORMULA:
----------------------
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V

Let's break this down step by step:

1. Q @ K^T (Query times Key transpose):
   - Computes a "similarity score" between every pair of positions
   - Result: [seq_len, seq_len] matrix of scores

2. / sqrt(d_k) (Scaling):
   - Without this, dot products get very large for high dimensions
   - Large values -> softmax becomes very peaked -> vanishing gradients
   - sqrt(d_k) keeps variance stable

3. softmax(...):
   - Converts scores to probabilities (sum to 1)
   - Each row tells us: "how much should position i attend to each other position?"

4. ... @ V (Multiply by Values):
   - Weighted sum of value vectors based on attention probabilities
   - "Gather information from positions I'm attending to"

QUERY, KEY, VALUE - INTUITION:
------------------------------
Think of it like a search engine:
    - Query (Q): "What am I looking for?"
    - Key (K): "What do I contain?" (like tags/metadata)
    - Value (V): "What information do I actually have?"

The Query asks a question, Keys determine relevance, Values provide the answer.
In self-attention, Q, K, V all come from the same input (just different projections).

WHY MULTI-HEAD?
---------------
Instead of one attention, we use h=8 parallel attention "heads":

    head_i = Attention(Q @ W_q_i, K @ W_k_i, V @ W_v_i)
    MultiHead = Concat(head_1, ..., head_h) @ W_o

Why multiple heads?
    - Each head can learn DIFFERENT attention patterns
    - Head 1 might focus on "nearby words"
    - Head 2 might focus on "the subject of the sentence"
    - Head 3 might focus on "syntactic relationships"
    - etc.

It's like having multiple "perspectives" on the same data!

DIMENSION BREAKDOWN:
--------------------
    d_model = 512, n_heads = 8 -> d_k = d_v = 512/8 = 64

    Input: [batch, seq_len, 512]
    Per head: [batch, seq_len, 64] for Q, K, V
    After attention: [batch, seq_len, 64] per head
    Concatenated: [batch, seq_len, 512]
    After W_o: [batch, seq_len, 512]

MASKING:
--------
Sometimes we need to prevent attention to certain positions:
    - Padding mask: Don't attend to [PAD] tokens
    - Causal mask: In decoder, don't "peek" at future tokens

We do this by setting masked scores to -infinity before softmax.
softmax(-inf) = 0, so those positions get zero attention weight.

TENSOR SHAPES (DETAILED):
-------------------------
    Input: [batch, seq_len, d_model]
    After W_q/W_k/W_v: [batch, seq_len, d_model]
    After reshape for heads: [batch, seq_len, n_heads, d_k]
    After transpose: [batch, n_heads, seq_len, d_k]
    Q @ K^T: [batch, n_heads, seq_len, seq_len]
    After softmax @ V: [batch, n_heads, seq_len, d_k]
    After concat: [batch, seq_len, d_model]
    After W_o: [batch, seq_len, d_model]
"""
class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads

        # d_model must be divisible by n_heads so we can split evenly
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # d_k: dimension per head (64 if d_model=512 and n_heads=8)
        self.d_k = d_model // n_heads

        # Weight matrices for Q, K, V projections
        # Each is [d_model, d_model] but conceptually [d_model, n_heads * d_k]
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection: combines information from all heads
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout: nn.Dropout):
        """
        Scaled Dot-Product Attention

        Args:
            query: [batch, n_heads, seq_len, d_k]
            key:   [batch, n_heads, seq_len, d_k]
            value: [batch, n_heads, seq_len, d_k]
            mask:  [batch, 1, 1, seq_len] or [batch, 1, seq_len, seq_len]
            dropout: dropout layer

        Returns:
            output: [batch, n_heads, seq_len, d_k]
            attention_scores: [batch, n_heads, seq_len, seq_len]
        """
        d_k = query.shape[-1]

        # Step 1: Q @ K^T -> [batch, n_heads, seq_len, seq_len]
        # Each entry (i,j) = "how much should position i attend to position j?"
        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)

        # Step 2: Apply mask (if provided)
        # Set masked positions to -inf so softmax gives them ~0 weight
        if mask is not None:
            attention_scores.masked_fill_(mask == 0, -1e9)

        # Step 3: Softmax to get probabilities
        # Each row sums to 1: "attention distribution" for that position
        attention_scores = attention_scores.softmax(dim=-1)

        # Step 4: Dropout for regularization
        if dropout is not None:
            attention_scores = dropout(attention_scores)

        # Step 5: Weighted sum of values
        # [batch, n_heads, seq_len, seq_len] @ [batch, n_heads, seq_len, d_k]
        # -> [batch, n_heads, seq_len, d_k]
        return (attention_scores @ value), attention_scores

    def forward(self, q, k, v, mask):
        """
        Multi-Head Attention forward pass

        In self-attention: q = k = v = same input (GPT-like)
        In cross-attention: q = decoder input, k = v = encoder output (OG-like; seq2seq translation)

        Args:
            q: Query input [batch, seq_len, d_model]
            k: Key input [batch, seq_len, d_model]
            v: Value input [batch, seq_len, d_model]
            mask: Attention mask

        Returns:
            output: [batch, seq_len, d_model]
        """
        # Step 1: Linear projections
        query = self.w_q(q)  # [batch, seq_len, d_model]
        key = self.w_k(k)
        value = self.w_v(v)

        # Step 2: Reshape for multi-head attention
        # [batch, seq_len, d_model] -> [batch, seq_len, n_heads, d_k]
        # Then transpose to [batch, n_heads, seq_len, d_k]
        # This lets us process all heads in parallel!
        query = query.view(query.shape[0], query.shape[1], self.n_heads, self.d_k).transpose(1, 2)
        key = key.view(key.shape[0], key.shape[1], self.n_heads, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.n_heads, self.d_k).transpose(1, 2)

        # Step 3: Apply attention
        x, self.attention_scores = MultiHeadAttentionBlock.attention(query, key, value, mask, self.dropout)

        # Step 4: Concatenate heads
        # [batch, n_heads, seq_len, d_k] -> [batch, seq_len, n_heads, d_k]
        # -> [batch, seq_len, d_model]
        # .contiguous() ensures memory is laid out correctly for .view()
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.n_heads * self.d_k)

        # Step 5: Final linear projection
        return self.w_o(x)


"""
================================================================================
RESIDUAL CONNECTIONS (Section 5.1 - Also called "Skip Connections")
================================================================================

WHAT IS A RESIDUAL CONNECTION?
------------------------------
Instead of: output = sublayer(x)
We do:      output = x + sublayer(LayerNorm(x))

The input "skips over" the sublayer and gets added to the output.

WHY RESIDUAL CONNECTIONS?
-------------------------
1. GRADIENT FLOW: In deep networks, gradients can vanish as they backpropagate.
   The skip connection provides a "gradient highway" - gradients can flow
   directly back through the addition without going through the sublayer.

2. EASIER OPTIMIZATION: The sublayer only needs to learn the "residual"
   (the difference from identity). Learning "do nothing" is easy (output 0).

3. ENSEMBLE EFFECT: Residual networks can be seen as an ensemble of many
   paths of different lengths through the network.

PRE-NORM vs POST-NORM:
----------------------
Original paper (Post-Norm): x + Sublayer(x), then LayerNorm
This implementation (Pre-Norm): x + Sublayer(LayerNorm(x))

Pre-Norm is now preferred because:
    - More stable training (especially for deep models)
    - Gradients flow more easily
    - Works better without learning rate warmup

TENSOR SHAPES:
--------------
    Input x: [batch, seq_len, d_model]
    Output:  [batch, seq_len, d_model] (same shape!)
"""
class ResidualConnection(nn.Module):

    def __init__(self, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.normalization = LayerNormalization()

    def forward(self, x, sublayer):
        """
        Args:
            x: Input tensor [batch, seq_len, d_model]
            sublayer: A callable (function/lambda) that processes normalized x

        Returns:
            x + dropout(sublayer(LayerNorm(x)))
        """
        # Pre-Norm: normalize first, then apply sublayer, then add residual
        return x + self.dropout(sublayer(self.normalization(x)))


"""
================================================================================
ENCODER BLOCK (One layer of the Encoder - Section 3.1)
================================================================================

WHAT'S IN AN ENCODER BLOCK?
---------------------------
Each encoder block has two sub-layers:

    1. Multi-Head Self-Attention
       - Each position attends to ALL positions in the input
       - "What other words are relevant to understanding this word?"

    2. Position-wise Feed-Forward Network
       - Process each position independently
       - "Now that I know the context, let me think about it"

Both sub-layers have:
    - Residual connection (add input to output)
    - Layer normalization (stabilize training)
    - Dropout (regularization)

SELF-ATTENTION IN ENCODER:
--------------------------
Q = K = V = input (all from the same source)
Each position can attend to every other position (no masking needed for
padding positions aside from padding mask).

TENSOR SHAPES:
--------------
    Input:  [batch, seq_len, d_model]
    Output: [batch, seq_len, d_model]
"""
class EncoderBlock(nn.Module):

    def __init__(self, self_attention_block: MultiHeadAttentionBlock,
                 feed_forward_block: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        # Two residual connections: one for attention, one for FFN
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        """
        Args:
            x: Input tensor [batch, seq_len, d_model]
            src_mask: Padding mask to ignore [PAD] tokens

        Returns:
            Output tensor [batch, seq_len, d_model]
        """
        # Sub-layer 1: Self-attention with residual
        # The lambda passes x as Q, K, and V (self-attention)
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))

        # Sub-layer 2: Feed-forward with residual
        x = self.residual_connections[1](x, self.feed_forward_block)

        return x


"""
================================================================================
ENCODER (The full encoder stack - Section 3.1)
================================================================================

WHAT IS THE ENCODER?
--------------------
The encoder is a stack of N identical encoder blocks (N=6 in the paper).
It processes the entire input sequence and produces a rich representation
that the decoder can attend to.

Each block refines the representation:
    - Block 1: Basic word relationships
    - Block 2-3: Syntactic patterns
    - Block 4-5: Semantic understanding
    - Block 6: High-level meaning

The final LayerNorm ensures stable outputs.

TENSOR SHAPES:
--------------
    Input:  [batch, seq_len, d_model]
    Output: [batch, seq_len, d_model]
"""
class Encoder(nn.Module):

    def __init__(self, n_layers: nn.ModuleList):
        super().__init__()
        self.n_layers = n_layers
        self.normalization = LayerNormalization()

    def forward(self, x, mask):
        # Pass through each encoder block sequentially
        for layer in self.n_layers:
            x = layer(x, mask)

        # Final layer normalization
        return self.normalization(x)


"""
================================================================================
DECODER BLOCK (One layer of the Decoder - Section 3.1)
================================================================================

WHAT'S IN A DECODER BLOCK?
--------------------------
Each decoder block has THREE sub-layers (one more than encoder!):

    1. MASKED Self-Attention
       - Each position can only attend to PREVIOUS positions
       - Prevents "cheating" by looking at future tokens during training

    2. Cross-Attention (Encoder-Decoder Attention)
       - Queries come from decoder, Keys/Values from encoder output
       - "What parts of the input are relevant for generating this output?"

    3. Position-wise Feed-Forward Network
       - Same as encoder

MASKED SELF-ATTENTION:
----------------------
Uses a causal mask (lower triangular matrix):

    0         [1, 0, 0, 0]  <- pos 0 can only see pos 0
    1         [1, 1, 0, 0]  <- pos 1 can see pos 0, 1
    2         [1, 1, 1, 0]  <- pos 2 can see pos 0, 1, 2
    n         and so on until max_seq_len

This ensures autoregressive generation: each token is predicted based
only on previously generated tokens.

CROSS-ATTENTION:
----------------
Q = decoder hidden state (what am I looking for?)
K = encoder output (what does the input contain?)
V = encoder output (what information to retrieve?)

Example: Translating "The cat sat" to French
    - Generating "Le": Q asks "what's the subject?", K/V point to "The cat"
    - Generating "chat": Q asks "what's the noun?", K/V point to "cat"

TENSOR SHAPES:
--------------
    decoder_input: [batch, tgt_seq_len, d_model]
    encoder_output: [batch, src_seq_len, d_model]
    output: [batch, tgt_seq_len, d_model]
"""
class DecoderBlock(nn.Module):

    def __init__(self, self_attention_block: MultiHeadAttentionBlock,
                 cross_attention_block: MultiHeadAttentionBlock,
                 feed_forward_block: FeedForwardBlock, dropout: float):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward_block = feed_forward_block
        # Three residual connections: masked self-attn, cross-attn, FFN
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])

    def forward(self, x, encoder_out, src_mask, tgt_mask):
        """
        Args:
            x: Decoder input [batch, tgt_seq_len, d_model]
            encoder_out: Encoder output [batch, src_seq_len, d_model]
            src_mask: Mask for encoder output (padding mask)
            tgt_mask: Mask for decoder input (causal + padding mask)

        Returns:
            output: [batch, tgt_seq_len, d_model]
        """
        # Sub-layer 1: Masked self-attention
        # x attends to itself with causal masking (can't see future)
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, tgt_mask))

        # Sub-layer 2: Cross-attention
        # Q from decoder, K and V from encoder output
        x = self.residual_connections[1](x, lambda x: self.cross_attention_block(x, encoder_out, encoder_out, src_mask))

        # Sub-layer 3: Feed-forward
        x = self.residual_connections[2](x, self.feed_forward_block)

        return x


"""
================================================================================
DECODER (The full decoder stack - Section 3.1)
================================================================================

WHAT IS THE DECODER?
--------------------
The decoder generates the output sequence one token at a time, attending to:
    1. Previously generated tokens (masked self-attention)
    2. The full encoder output (cross-attention)

Like the encoder, it's a stack of N identical decoder blocks.

AUTOREGRESSIVE GENERATION:
--------------------------
During inference, the decoder generates one token at a time:

    Step 1: Input [START] -> Output prob distribution -> Sample "The"
    Step 2: Input [START, The] -> Output prob distribution -> Sample "cat"
    Step 3: Input [START, The, cat] -> ... -> "sat"
    ...until [END] token (or other special token) is generated

During training, we use "teacher forcing":
    - Feed the ENTIRE target sequence (shifted right)
    - Causal mask prevents cheating
    - All positions computed in parallel (efficient!)

TENSOR SHAPES:
--------------
    decoder_input: [batch, tgt_seq_len, d_model]
    encoder_output: [batch, src_seq_len, d_model]
    output: [batch, tgt_seq_len, d_model]
"""
class Decoder(nn.Module):

    def __init__(self, n_layers: nn.ModuleList):
        super().__init__()
        self.n_layers = n_layers
        self.normalization = LayerNormalization()

    def forward(self, x, enc_out, src_mask, tgt_mask):
        # Pass through each decoder block
        for layer in self.n_layers:
            x = layer(x, enc_out, src_mask, tgt_mask)

        # Final layer normalization
        return self.normalization(x)


"""
================================================================================
PROJECTION LAYER (Output layer - Section 3.4)
================================================================================

WHAT IS THIS LAYER?
-------------------
The final layer that converts decoder outputs to vocabulary probabilities.

WHY LOG SOFTMAX?
----------------
1. NUMERICAL STABILITY: log(softmax(x)) can underflow for small probabilities.
   log_softmax computes this more stably.

2. LOSS COMPUTATION: Cross-entropy loss expects log probabilities.
   Using log_softmax here + NLLLoss = CrossEntropyLoss

3. EFFICIENCY: Avoids computing softmax twice (once here, once in loss).

WEIGHT TYING (Common Optimization):
-----------------------------------
Often, this projection matrix is TIED to the input embedding matrix (transposed).
Intuition: "The embedding that represents 'cat' should also be what we look for
when trying to output 'cat'."

This reduces parameters and often improves performance!
(Not implemented here for clarity, but worth knowing about.)

TENSOR SHAPES:
--------------
    Input:  [batch, seq_len, d_model] (decoder output)
    Output: [batch, seq_len, vocab_size] (log probabilities)
"""
class LastLinear(nn.Module):

    def __init__(self, d_model, vocab_size):
        super().__init__()
        # Project from d_model dimensions to vocabulary size
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # Apply linear projection then log softmax
        # dim=-1 means softmax over the last dimension (vocab_size)
        return torch.log_softmax(self.fc(x), dim=-1)


"""
================================================================================
THE TRANSFORMER (Putting it all together! - The complete model)
================================================================================

THE TRAINING PROCESS:
---------------------
1. Source sentence goes through encoder -> encoder_output
2. Target sentence (shifted right, with [START] prepended) goes through decoder
3. Decoder attends to encoder_output via cross-attention
4. Output probabilities compared to target (shifted left) via cross-entropy loss
5. Backpropagation updates all weights

THE INFERENCE PROCESS:
----------------------
1. Source sentence goes through encoder ONCE -> encoder_output
2. Start with [START] token
3. Generate one token at a time:
   a. Decode with current sequence
   b. Take argmax (or sample) from output probabilities
   c. Append to sequence
   d. Repeat until [END] or max length

KEY METHODS:
------------
    encode(): Process source sequence through encoder
    decode(): Process target sequence through decoder (using encoder output)
    linear(): Convert decoder output to vocabulary probabilities
"""
class Transformer(nn.Module):

    def __init__(self, encoder: Encoder, decoder: Decoder,
                 src_embed: InputEmbeddings, tgt_embed: InputEmbeddings,
                 src_pos: PositionalEmbeddings, tgt_pos: PositionalEmbeddings,
                 last_linear: LastLinear):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.last_linear = last_linear

    def encode(self, src, src_mask):
        """
        Encode the source sequence.

        Args:
            src: Source token indices [batch, src_seq_len]
            src_mask: Padding mask for source [batch, 1, 1, src_seq_len]

        Returns:
            Encoder output [batch, src_seq_len, d_model]
        """
        # Embed tokens and add positional information
        src = self.src_embed(src)
        src = self.src_pos(src)
        # Pass through encoder stack
        return self.encoder(src, src_mask)

    def decode(self, enc_out, src_mask, tgt, tgt_mask):
        """
        Decode the target sequence given encoder output.

        Args:
            enc_out: Encoder output [batch, src_seq_len, d_model]
            src_mask: Padding mask for source
            tgt: Target token indices [batch, tgt_seq_len]
            tgt_mask: Causal + padding mask for target

        Returns:
            Decoder output [batch, tgt_seq_len, d_model]
        """
        # Embed tokens and add positional information
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        # Pass through decoder stack
        return self.decoder(tgt, enc_out, src_mask, tgt_mask)

    def linear(self, x):
        """
        Project decoder output to vocabulary probabilities.

        Args:
            x: Decoder output [batch, seq_len, d_model]

        Returns:
            Log probabilities [batch, seq_len, vocab_size]
        """
        return self.last_linear(x)


"""
================================================================================
BUILD TRANSFORMER MODEL (Factory function to create a complete transformer)
================================================================================

This function assembles all the components into a complete transformer model
with the specified hyperparameters.

DEFAULT HYPERPARAMETERS (from the original paper):
--------------------------------------------------
    d_model = 512      # Model dimension (embedding size)
    n_layers = 6       # Number of encoder/decoder blocks
    n_heads = 8        # Number of attention heads
    d_ff = 2048        # Feed-forward hidden dimension (4 * d_model)
    dropout = 0.1      # Dropout rate

PARAMETER COUNT (approximate for base model):
---------------------------------------------
    Embeddings: 2 * vocab_size * d_model (source + target)
    Per encoder block: 4 * d_model^2 + 2 * d_model * d_ff
    Per decoder block: 6 * d_model^2 + 2 * d_model * d_ff
    Total: ~65M parameters for base model (vocab_size=32000)

XAVIER INITIALIZATION:
----------------------
We initialize weights using Xavier/Glorot uniform initialization.
This keeps the variance of activations stable across layers:
    - Prevents vanishing gradients (weights too small)
    - Prevents exploding gradients (weights too large)
"""
def build_transformer_model(src_vocab_size: int, tgt_vocab_size: int,
                            src_seq_len: int, tgt_seq_len: int,
                            d_model: int = 512, n_layers: int = 6,
                            n_heads: int = 8, dropout: float = 0.1,
                            hidden_size: int = 2048):
    """
    Build a complete Transformer model.

    Args:
        src_vocab_size: Size of source vocabulary
        tgt_vocab_size: Size of target vocabulary
        src_seq_len: Maximum source sequence length
        tgt_seq_len: Maximum target sequence length
        d_model: Model dimension (default 512)
        n_layers: Number of encoder/decoder layers (default 6)
        n_heads: Number of attention heads (default 8)
        dropout: Dropout rate (default 0.1)
        hidden_size: Feed-forward hidden dimension (default 2048)

    Returns:
        A complete Transformer model ready for training
    """

    # Create embedding layers
    src_embed = InputEmbeddings(d_model, src_vocab_size)
    tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

    # Create positional encoding layers
    src_pos = PositionalEmbeddings(d_model, src_seq_len, dropout)
    tgt_pos = PositionalEmbeddings(d_model, tgt_seq_len, dropout)

    # Create encoder blocks
    encoder_blocks = []
    for _ in range(n_layers):
        encoder_self_attention = MultiHeadAttentionBlock(d_model, n_heads, dropout)
        feed_forward = FeedForwardBlock(d_model, hidden_size, dropout)
        encoder_block = EncoderBlock(encoder_self_attention, feed_forward, dropout)
        encoder_blocks.append(encoder_block)

    # Create decoder blocks
    decoder_blocks = []
    for _ in range(n_layers):
        decoder_self_attention = MultiHeadAttentionBlock(d_model, n_heads, dropout)
        decoder_cross_attention = MultiHeadAttentionBlock(d_model, n_heads, dropout)
        feed_forward = FeedForwardBlock(d_model, hidden_size, dropout)
        decoder_block = DecoderBlock(decoder_self_attention, decoder_cross_attention, feed_forward, dropout)
        decoder_blocks.append(decoder_block)

    # Create encoder and decoder
    encoder = Encoder(nn.ModuleList(encoder_blocks))
    decoder = Decoder(nn.ModuleList(decoder_blocks))

    # Create output projection layer
    last_layer = LastLinear(d_model, tgt_vocab_size)

    # Assemble the transformer
    transformer = Transformer(
        encoder=encoder,
        decoder=decoder,
        src_embed=src_embed,
        tgt_embed=tgt_embed,
        src_pos=src_pos,
        tgt_pos=tgt_pos,
        last_linear=last_layer
    )

    # Initialize parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    return transformer

if __name__ == "__main__":
    model = build_transformer_model(
        src_vocab_size=52000,
        tgt_vocab_size=52000,
        src_seq_len=1024,
        tgt_seq_len=1024,
        d_model=512,
        n_layers=12,
        n_heads=16,
        dropout=0.1,
        hidden_size=2048
    )
    print(model)

