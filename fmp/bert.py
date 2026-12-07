"""
BERT — complete from-scratch implementation for sequence classification.

Variants: Tiny / Small / Medium / Base / Large.

Architecture follows "BERT: Pre-training of Deep Bidirectional Transformers
for Language Understanding" (Devlin et al., NAACL 2019).  Every layer is
plain PyTorch so that downstream code (e.g. FMP module pool) can freely
inspect / slice parameters.

Variant | hidden | layers | heads | intermediate | params (vocab=30522, cls=3)
--------+--------+--------+-------+--------------+--------------------------
Tiny    |   128  |    2   |   2   |     512      |   ~4.4M
Small   |   256  |    4   |   4   |    1024      |  ~11.2M
Medium  |   512  |    8   |   8   |    2048      |  ~41.4M
Base    |   768  |   12   |  12   |    3072      | ~109.5M
Large   |  1024  |   24   |  16   |    4096      | ~335.1M
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class BertConfig:
    """Hyper-parameters for a single BERT variant."""
    vocab_size: int = 30522
    hidden_size: int = 768
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int = 3072       # usually 4 × hidden_size
    hidden_act: str = "gelu"
    hidden_dropout_prob: float = 0.1
    attention_probs_dropout_prob: float = 0.1
    max_position_embeddings: int = 512
    type_vocab_size: int = 2            # token_type_ids (segment A / B)
    layer_norm_eps: float = 1e-12
    num_labels: int = 3                 # for classification head

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


# Pre-defined variant configs
BERT_VARIANTS = {
    "tiny":   dict(hidden_size=128,  num_hidden_layers=2,  num_attention_heads=2,  intermediate_size=512),
    "small":  dict(hidden_size=256,  num_hidden_layers=4,  num_attention_heads=4,  intermediate_size=1024),
    "medium": dict(hidden_size=512,  num_hidden_layers=8,  num_attention_heads=8,  intermediate_size=2048),
    "base":   dict(hidden_size=768,  num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072),
    "large":  dict(hidden_size=1024, num_hidden_layers=24, num_attention_heads=16, intermediate_size=4096),
}


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
class BertEmbeddings(nn.Module):
    """Token + position + token-type embeddings, followed by LayerNorm + Dropout."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)
        self.token_type_embeddings = nn.Embedding(cfg.type_vocab_size, cfg.hidden_size)

        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

        # position_ids buffer (not a parameter)
        self.register_buffer(
            "position_ids",
            torch.arange(cfg.max_position_embeddings).unsqueeze(0),  # (1, max_pos)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = input_ids.size(1)
        position_ids = self.position_ids[:, :seq_len]  # (1, S)

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        word_emb = self.word_embeddings(input_ids)               # (B, S, H)
        pos_emb = self.position_embeddings(position_ids)         # (1, S, H)
        type_emb = self.token_type_embeddings(token_type_ids)    # (B, S, H)

        embeddings = word_emb + pos_emb + type_emb
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


# ---------------------------------------------------------------------------
# Self-Attention
# ---------------------------------------------------------------------------
class BertSelfAttention(nn.Module):
    """Multi-head self-attention (Q, K, V projections + output projection)."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.all_head_size = self.num_heads * self.head_dim   # == hidden_size

        self.query = nn.Linear(cfg.hidden_size, self.all_head_size)
        self.key = nn.Linear(cfg.hidden_size, self.all_head_size)
        self.value = nn.Linear(cfg.hidden_size, self.all_head_size)

        self.attn_dropout = nn.Dropout(cfg.attention_probs_dropout_prob)

    def _transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """(B, S, H*d) -> (B, H, S, d)"""
        B, S, _ = x.shape
        x = x.view(B, S, self.num_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = self._transpose_for_scores(self.query(hidden_states))  # (B, H, S, d)
        k = self._transpose_for_scores(self.key(hidden_states))
        v = self._transpose_for_scores(self.value(hidden_states))

        attn_scores = torch.matmul(q, k.transpose(-2, -1))  # (B, H, S, S)
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        if attention_mask is not None:
            # attention_mask: (B, 1, 1, S)  — additive mask, 0 for real tokens, -inf for pad
            attn_scores = attn_scores + attention_mask

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs, v)                # (B, H, S, d)
        context = context.permute(0, 2, 1, 3).contiguous()   # (B, S, H, d)
        context = context.view(context.size(0), context.size(1), -1)  # (B, S, H*d)
        return context


class BertSelfOutput(nn.Module):
    """Dense projection + residual + LayerNorm after self-attention."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor,
                input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class BertAttention(nn.Module):
    """Self-attention + output projection (residual + LN)."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.self_attn = BertSelfAttention(cfg)
        self.output = BertSelfOutput(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self_output = self.self_attn(hidden_states, attention_mask)
        output = self.output(self_output, hidden_states)
        return output


# ---------------------------------------------------------------------------
# Feed-Forward (Intermediate + Output)
# ---------------------------------------------------------------------------
class BertIntermediate(nn.Module):
    """First linear layer of the FFN: hidden_size → intermediate_size + GELU."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        if cfg.hidden_act == "gelu":
            self.act = nn.GELU()
        elif cfg.hidden_act == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported hidden_act: {cfg.hidden_act}")

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.act(hidden_states)
        return hidden_states


class BertOutput(nn.Module):
    """Second linear layer of the FFN: intermediate_size → hidden_size + residual + LN."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states: torch.Tensor,
                input_tensor: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


# ---------------------------------------------------------------------------
# Transformer Layer
# ---------------------------------------------------------------------------
class BertLayer(nn.Module):
    """Single BERT encoder layer: Attention → FFN."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.attention = BertAttention(cfg)
        self.intermediate = BertIntermediate(cfg)
        self.output = BertOutput(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_output = self.attention(hidden_states, attention_mask)
        intermediate_output = self.intermediate(attn_output)
        layer_output = self.output(intermediate_output, attn_output)
        return layer_output


# ---------------------------------------------------------------------------
# Encoder (stack of layers)
# ---------------------------------------------------------------------------
class BertEncoder(nn.Module):
    """Stack of ``BertLayer`` modules."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        layers = OrderedDict()
        for i in range(cfg.num_hidden_layers):
            layers[f"layer_{i}"] = BertLayer(cfg)
        self.layers = nn.Sequential(layers)
        self.num_hidden_layers = cfg.num_hidden_layers

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        return hidden_states


# ---------------------------------------------------------------------------
# Pooler
# ---------------------------------------------------------------------------
class BertPooler(nn.Module):
    """Take the [CLS] token output and project through a dense + tanh."""

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # hidden_states: (B, S, H) → take first token
        cls_token = hidden_states[:, 0]
        pooled = self.dense(cls_token)
        pooled = self.activation(pooled)
        return pooled


# ---------------------------------------------------------------------------
# Full BERT model
# ---------------------------------------------------------------------------
class BertModel(nn.Module):
    """BERT encoder: Embeddings → Encoder → Pooler.

    Parameters
    ----------
    cfg : BertConfig
        All hyper-parameters.
    """

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embeddings = BertEmbeddings(cfg)
        self.encoder = BertEncoder(cfg)
        self.pooler = BertPooler(cfg)

        self._init_weights()

    def _init_weights(self) -> None:
        self.apply(self._init_module)

    @staticmethod
    def _init_module(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.padding_idx is not None:
                nn.init.zeros_(m.weight[m.padding_idx])
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def _get_extended_attention_mask(
        self, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Convert (B, S) binary mask to (B, 1, 1, S) additive mask."""
        # 1.0 for real tokens, 0.0 for pad → 0.0 for real, -10000.0 for pad
        extended = attention_mask[:, None, None, :]        # (B, 1, 1, S)
        extended = (1.0 - extended.float()) * -10000.0
        return extended

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        extended_mask = self._get_extended_attention_mask(attention_mask)
        embeddings = self.embeddings(input_ids, token_type_ids)
        encoder_output = self.encoder(embeddings, extended_mask)
        pooled_output = self.pooler(encoder_output)
        return pooled_output                               # (B, H)


# ---------------------------------------------------------------------------
# Classification head
# ---------------------------------------------------------------------------
class BertForSequenceClassification(nn.Module):
    """BERT + linear classification head.

    This is the model used for MNLI and similar tasks.

    The ``forward`` method returns an object with ``.loss`` and ``.logits``
    attributes so that existing FedAvg training code (which checks for
    ``outputs.loss``) works without modification.
    """

    def __init__(self, cfg: BertConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.bert = BertModel(cfg)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)
        self.classifier = nn.Linear(cfg.hidden_size, cfg.num_labels)
        # re-init classifier (already covered by BertModel._init_weights
        # but be explicit)
        nn.init.normal_(self.classifier.weight, std=0.02)
        nn.init.zeros_(self.classifier.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> "_BertOutput":
        pooled = self.bert(input_ids, attention_mask, token_type_ids)  # (B, H)
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)                               # (B, C)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        return _BertOutput(loss=loss, logits=logits)


class _BertOutput:
    """Lightweight container that mimics HuggingFace model output."""
    __slots__ = ("loss", "logits")

    def __init__(self, loss: Optional[torch.Tensor], logits: torch.Tensor) -> None:
        self.loss = loss
        self.logits = logits


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------
def _build_bert(variant: str, num_labels: int = 3,
                vocab_size: int = 30522,
                max_position_embeddings: int = 512,
                **overrides) -> BertForSequenceClassification:
    """Internal helper: build a BERT classifier with the named variant config."""
    variant = variant.lower().strip()
    if variant not in BERT_VARIANTS:
        raise ValueError(
            f"Unknown BERT variant {variant!r}. "
            f"Choose from {list(BERT_VARIANTS.keys())}"
        )
    kw = dict(
        vocab_size=vocab_size,
        max_position_embeddings=max_position_embeddings,
        num_labels=num_labels,
        **BERT_VARIANTS[variant],
        **overrides,
    )
    cfg = BertConfig(**kw)
    return BertForSequenceClassification(cfg)


def bert_tiny(num_labels: int = 3, **kw) -> BertForSequenceClassification:
    """BERT-Tiny  (hidden=128, layers=2, heads=2).  ~4.4M params."""
    return _build_bert("tiny", num_labels, **kw)


def bert_small(num_labels: int = 3, **kw) -> BertForSequenceClassification:
    """BERT-Small (hidden=256, layers=4, heads=4).  ~11.2M params."""
    return _build_bert("small", num_labels, **kw)


def bert_medium(num_labels: int = 3, **kw) -> BertForSequenceClassification:
    """BERT-Medium (hidden=512, layers=8, heads=8).  ~41.4M params."""
    return _build_bert("medium", num_labels, **kw)


def bert_base(num_labels: int = 3, **kw) -> BertForSequenceClassification:
    """BERT-Base  (hidden=768, layers=12, heads=12). ~109.5M params."""
    return _build_bert("base", num_labels, **kw)


def bert_large(num_labels: int = 3, **kw) -> BertForSequenceClassification:
    """BERT-Large (hidden=1024, layers=24, heads=16). ~335.1M params."""
    return _build_bert("large", num_labels, **kw)
