import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv

torch.manual_seed(42)

dataset = Planetoid(
    root='data',
    name='Cora'
)

data = dataset[0]

class GCN(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GCNConv(
            dataset.num_features,
            8
        )

        self.conv2 = GCNConv(
            8,
            dataset.num_classes
        )

    def forward(self, x, edge_index):

        x = self.conv1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = F.dropout(
            x,
            p=0.5,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index
        )

        return x


model = GCN()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=5e-4
)


for epoch in range(100):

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

        model.eval()

        with torch.no_grad():

            pred = model(
                data.x,
                data.edge_index
            ).argmax(dim=1)

            train_acc = (
                pred[data.train_mask]
                == data.y[data.train_mask]
            ).float().mean()

            val_acc = (
                pred[data.val_mask]
                == data.y[data.val_mask]
            ).float().mean()

        model.train()

        print(
            f"Epoch {epoch}, "
            f"Loss: {loss:.4f}, "
            f"Train Acc: {train_acc:.4f}, "
            f"Val Acc: {val_acc:.4f}"
        )


model.eval()

with torch.no_grad():

    pred = model(
        data.x,
        data.edge_index
    ).argmax(dim=1)

    test_acc = (
        pred[data.test_mask]
        == data.y[data.test_mask]
    ).float().mean()

print(f"\nTest Accuracy: {test_acc:.4f}")