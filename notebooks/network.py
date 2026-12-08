"""The network and the training loop shared by all four parts."""

import torch
from torch import nn
from torch.nn import functional as F


class ConditionalTransformer(nn.Module):
    def __init__(self, features, bins, width=64, layers=2):
        super().__init__()
        # The embedding is an MLP rather than a single linear layer. With it, the attention score 
        # between two points can depend on how close their x values are, so a query can attend 
        # mostly to nearby context points.
        self.embed = nn.Sequential(
            nn.Linear(features, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=2 * width,
            dropout=0, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.head = nn.Linear(width, bins)

    def forward(self, context, queries):
        # Shapes: [batch, observations/queries, features] -> [batch, queries, bins].
        if context.shape[1] == 0:
            raise ValueError("At least one observation is needed.")
        tokens = torch.cat((context, queries), dim=1)
        mask = torch.zeros(tokens.shape[1], tokens.shape[1],
                           dtype=torch.bool, device=tokens.device)
        # No token attends to a query token. The output at each query then depends only
        # on the context and on that query, however many layers there are.
        mask[:, context.shape[1]:] = True
        hidden = self.encoder(self.embed(tokens), mask=mask)
        # No positional encoding: context order carries no information.
        return self.head(hidden[:, context.shape[1]:])


def train(model, sample_batch, steps=1000, loss_fn=None, *, optimizer=None, on_step=None):
    """Sample new tasks for each gradient step.

    loss_fn(logits, targets) replaces the cross-entropy over the bins. optimizer and on_step(step, losses, optimizer)
    let a caller keep its own optimizer and run code after each step, for example to save checkpoints.
    """
    model.train()
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []
    for step in range(steps):
        context, queries, targets = sample_batch()
        logits = model(context, queries)
        loss = (F.cross_entropy(logits.flatten(0, 1), targets.flatten())
                if loss_fn is None else loss_fn(logits, targets))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if on_step is not None:
            on_step(step + 1, losses, optimizer)
    model.eval()
    return losses
