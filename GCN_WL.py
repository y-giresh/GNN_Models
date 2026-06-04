import torch
import torch.nn.functional as F
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import GCNConv


torch.manual_seed(42)


dataset = KarateClub()
data = dataset[0]


num_nodes = data.num_nodes

train_mask = torch.zeros(
    num_nodes,
    dtype=torch.bool
)

test_mask = torch.zeros(
    num_nodes,
    dtype=torch.bool
)

indices = torch.randperm(num_nodes)

train_mask[indices[:20]] = True
test_mask[indices[20:]] = True

data.train_mask = train_mask
data.test_mask = test_mask


class GCN(torch.nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = GCNConv(
            dataset.num_features,
            16
        )

        self.conv2 = GCNConv(
            16,
            dataset.num_classes
        )

    def forward(
        self,
        x,
        edge_index
    ):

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
            == data.y[data.train_mask]
        ).float().mean()

        print(
            f"Epoch {epoch}, "
            f"Loss: {loss:.4f}, "
            f"Train Accuracy: {train_acc:.4f}"
        )



model.eval()

with torch.no_grad():

    pred = model(
        data.x,
        data.edge_index
    ).argmax(dim=1)

    correct = (
        pred[data.test_mask]
        == data.y[data.test_mask]
    ).sum()

    acc = (
        correct.float()
        / data.test_mask.sum()
    )

print(
    f"\nTest Accuracy: {acc:.4f}"
)