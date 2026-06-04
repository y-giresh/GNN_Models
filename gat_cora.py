import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GATConv


dataset = Planetoid(
    root="data/Cora",
    name="Cora"
)

data = dataset[0]


class GAT(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.gat1 = GATConv(
            dataset.num_features,
            8,
            heads=8,
            dropout=0.6
        )

        self.gat2 = GATConv(
            8 * 8,
            dataset.num_classes,
            heads=1,
            dropout=0.6
        )

    def forward(self, x, edge_index):

        x = F.dropout(
            x,
            p=0.6,
            training=self.training
        )

        x = self.gat1(
            x,
            edge_index
        )

        x = F.elu(x)

        x = F.dropout(
            x,
            p=0.6,
            training=self.training
        )

        x = self.gat2(
            x,
            edge_index
        )

        return x


model = GAT()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.005,
    weight_decay=5e-4
)


for epoch in range(200):

    model.train()

    optimizer.zero_grad()

    out = model(
        data.x,
        data.edge_index
    )

    loss = F.cross_entropy(
        out[data.train_mask],
        data.y[data.train_mask]
    )

    loss.backward()

    optimizer.step()

    if epoch % 20 == 0:
        print(
            f"Epoch {epoch}, Loss = {loss.item():.4f}"
        )


model.eval()

pred = model(
    data.x,
    data.edge_index
).argmax(dim=1)


correct = (
    pred[data.test_mask]
    ==
    data.y[data.test_mask]
).sum()


acc = int(correct) / int(data.test_mask.sum())

print(f"Test Accuracy = {acc:.4f}")