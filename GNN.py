import math
import random

graph = {
    0: [1, 2],
    1: [0, 2, 3],
    2: [0, 1],
    3: [1]
}

features = {
    0: [1.0, 0.0],
    1: [0.0, 1.0],
    2: [1.0, 1.0],
    3: [0.5, 0.5]
}


W = [
    [random.uniform(-1, 1), random.uniform(-1, 1)],
    [random.uniform(-1, 1), random.uniform(-1, 1)]
]


def relu(x):
    return max(0, x)



def matmul(vec, matrix):
    result = []

    for j in range(len(matrix[0])):
        s = 0
        for i in range(len(vec)):
            s += vec[i] * matrix[i][j]

        result.append(relu(s))

    return result



new_features = {}

for node in graph:

    neighbors = graph[node]

    agg = [0.0, 0.0]

    for nbr in neighbors:
        agg[0] += features[nbr][0]
        agg[1] += features[nbr][1]

    agg[0] /= len(neighbors)
    agg[1] /= len(neighbors)


    combined = [
        features[node][0] + agg[0],
        features[node][1] + agg[1]
    ]


    updated = matmul(combined, W)

    new_features[node] = updated



print("Updated Node Embeddings:\n")

for node in new_features:
    print("Node", node, ":", new_features[node])



print("\nNode Classes:")

for node in new_features:

    embedding = sum(new_features[node])
 
    if embedding > 1:
        print("Node", node, "-> Class 1")
    else:
        print("Node", node, "-> Class 0")