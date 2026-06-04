import math
import random

def relu(x):
    return max(0, x)

A = [
    [1, 1, 1, 0],
    [1, 1, 0, 1],
    [1, 0, 1, 1],
    [0, 1, 1, 1]
]

H = [
    [1, 0],
    [0, 1],
    [1, 1],
    [0, 0]
]

W = [
    [random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1)]
]

degree = []

for i in range(len(A)):
    degree.append(sum(A[i]))

D_inv_sqrt = []

for d in degree:
    D_inv_sqrt.append(1 / math.sqrt(d))

A_hat = []

n = len(A)

for i in range(n):

    row = []

    for j in range(n):

        value = D_inv_sqrt[i] * A[i][j] * D_inv_sqrt[j]

        row.append(value)

    A_hat.append(row)

AH = []

for i in range(n):

    row = []

    for j in range(len(H[0])):

        total = 0

        for k in range(n):

            total += A_hat[i][k] * H[k][j]

        row.append(total)

    AH.append(row)

output = []

for i in range(n):

    row = []

    for j in range(len(W[0])):

        total = 0

        for k in range(len(W)):

            total += AH[i][k] * W[k][j]

        row.append(round(total, 4))

    output.append(row)

for i in range(len(output)):
    for j in range(len(output[0])):

        output[i][j] = relu(output[i][j])

print("Random Weight Matrix:\n")

print("\nUpdated Node Embeddings:\n")

for i in range(len(output)):
    print("Node", i, ":", output[i])