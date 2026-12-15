"""PyTorch spam classifiers.

Two architectures (LSTM, CNN), each usable at the word level or the character
level. That gives a 2 x 2 design, so the effect of the tokenization can be
separated from the effect of the architecture:

                 word level      character level
    LSTM         word_lstm       char_lstm
    CNN          word_cnn        char_cnn

Both architectures summarise a message the same way (max over time), so the
only difference between them is how the features are computed.

Every model takes token ids of shape (B, T) plus the true lengths (B,) and
returns one logit per message (B,). sigmoid(logit) = P(spam).
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from spamrob.text_encoding import PAD


class LSTMClassifier(nn.Module):
    """Embedding -> bidirectional LSTM -> max over time -> linear layer."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden: int = 64,
                 dropout: float = 0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.lstm = nn.LSTM(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.dropout(self.embed(ids))                      # (B, T, E)
        # Packing tells the LSTM where each message really ends, so it does
        # not run over the padding.
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        states, _ = self.lstm(packed)
        states, _ = pad_packed_sequence(
            states, batch_first=True, total_length=ids.shape[1]
        )                                                      # (B, T, 2H)
        # Max over time, exactly as in the CNN below. (Using only the final
        # hidden state trained less reliably on 160-character sequences:
        # validation F1 about 0.90 instead of 0.93.)
        states = states.masked_fill((ids == PAD).unsqueeze(2), float("-inf"))
        summary = states.max(dim=1).values                     # (B, 2H)
        return self.out(self.dropout(summary)).squeeze(1)      # (B,)


class CNNClassifier(nn.Module):
    """Embedding -> two 1-D convolutions -> max over time -> linear layer."""

    def __init__(self, vocab_size: int, embed_dim: int = 64, channels: int = 64,
                 kernel: int = 5, dropout: float = 0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.conv1 = nn.Conv1d(embed_dim, channels, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(channels, channels, kernel, padding=kernel // 2)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(channels, 1)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        is_pad = (ids == PAD).unsqueeze(1)                     # (B, 1, T)
        x = self.dropout(self.embed(ids)).transpose(1, 2)      # (B, E, T)
        # After the first convolution the padding positions are no longer zero
        # (bias + ReLU). They are reset to zero so that the second convolution
        # sees the same thing whether a message was padded or not. Without
        # this, a prediction would depend on the other messages in the batch.
        x = torch.relu(self.conv1(x)).masked_fill(is_pad, 0.0)
        x = torch.relu(self.conv2(x))                          # (B, C, T)
        # Max over time = "did this pattern occur anywhere in the message?".
        # Padding positions are set to -inf so they can never be the maximum.
        x = x.masked_fill(is_pad, float("-inf"))
        summary = x.max(dim=2).values                          # (B, C)
        return self.out(self.dropout(summary)).squeeze(1)      # (B,)


# name -> (tokenization level, architecture)
NEURAL_MODELS = {
    "word_lstm": ("word", "lstm"),
    "word_cnn": ("word", "cnn"),
    "char_lstm": ("char", "lstm"),
    "char_cnn": ("char", "cnn"),
}


def build_model(name: str, vocab_size: int) -> nn.Module:
    level, arch = NEURAL_MODELS[name]
    if arch == "lstm":
        return LSTMClassifier(vocab_size)
    # A window of 3 words or 5 characters
    return CNNClassifier(vocab_size, kernel=3 if level == "word" else 5)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
