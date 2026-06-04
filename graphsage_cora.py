import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv


dataset = Planetoid(
    root='data',
    name='Cora'
)

data = dataset[0]

print(data)


class GraphSAGE(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = SAGEConv(
            dataset.num_features,
            16
        )

        self.conv2 = SAGEConv(
            16,
            dataset.num_classes
        )

    def forward(self, x, edge_index):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = self.conv2(
            x,
            edge_index
        )

        return x


model = GraphSAGE()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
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

        pred = out.argmax(dim=1)

        train_acc = (
            pred[data.train_mask]
            ==
            data.y[data.train_mask]
        ).sum() / data.train_mask.sum()

        print(
            f"Epoch {epoch}, "
            f"Loss: {loss:.4f}, "
            f"Train Acc: {train_acc:.4f}"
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

print(f"\nTest Accuracy: {acc:.4f}")