import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GINConv


dataset = Planetoid(
    root="data/Cora",
    name="Cora"
)

data = dataset[0]


class GIN(torch.nn.Module):

    def __init__(self):
        super().__init__()

        mlp1 = torch.nn.Sequential(
            torch.nn.Linear(
                dataset.num_features,
                16
            ),
            torch.nn.ReLU(),
            torch.nn.Linear(
                16,
                16
            )
        )

        mlp2 = torch.nn.Sequential(
            torch.nn.Linear(
                16,
                dataset.num_classes
            )
        )

        self.gin1 = GINConv(
            mlp1
        )

        self.gin2 = GINConv(
            mlp2
        )

    def forward(
        self,
        x,
        edge_index
    ):

        x = self.gin1(
            x,
            edge_index
        )

        x = F.relu(x)

        x = self.gin2(
            x,
            edge_index
        )

        return x


model = GIN()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

criterion = torch.nn.CrossEntropyLoss()


for epoch in range(200):

    model.train()

    optimizer.zero_grad()

    out = model(
        data.x,
        data.edge_index
    )

    loss = criterion(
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

out = model(
    data.x,
    data.edge_index
)

pred = out.argmax(
    dim=1
)

correct = (
    pred[data.test_mask]
    ==
    data.y[data.test_mask]
).sum()

accuracy = (
    int(correct)
    /
    int(data.test_mask.sum())
)

print(
    f"\nTest Accuracy = {accuracy:.4f}"
)