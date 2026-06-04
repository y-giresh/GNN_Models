import torch
import torch.nn.functional as F
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import SAGEConv


dataset = KarateClub()
data = dataset[0]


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

        x = self.conv1(x, edge_index)
        x = F.relu(x)

   
        x = self.conv2(x, edge_index)

        return x


model = GraphSAGE()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)


for epoch in range(201):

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
            f"Epoch {epoch}, "
            f"Loss: {loss.item():.4f}"
        )


model.eval()

pred = model(
    data.x,
    data.edge_index
).argmax(dim=1)

correct = (
    pred[data.train_mask]
    == data.y[data.train_mask]
).sum()

acc = int(correct) / int(data.train_mask.sum())

print(f"Accuracy: {acc:.4f}")