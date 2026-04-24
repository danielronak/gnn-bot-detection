import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import networkx as nx
import numpy as np
import random

# 1. Define the Graph Neural Network
class GCN(torch.nn.Module):
    def __init__(self, hidden_channels):
        super(GCN, self).__init__()
        torch.manual_seed(42)
        # Input features: 3
        self.conv1 = GCNConv(3, hidden_channels) 
        # Output classes: 2
        self.conv2 = GCNConv(hidden_channels, 2) 

    def forward(self, x, edge_index):
        # First layer computes the Node Embeddings
        embedding = self.conv1(x, edge_index) 
        h = embedding.relu()
        h = F.dropout(h, p=0.5, training=self.training)
        # Second layer outputs the final classification
        out = self.conv2(h, edge_index)
        
        # We now return BOTH the final predictions and the intermediate embeddings
        return out, embedding

# 2. Generate a Synthetic Social Network
def generate_synthetic_social_network(num_nodes=100):
    G = nx.barabasi_albert_graph(num_nodes, 2)
    
    x_features = []
    y_labels = []
    
    for i in range(num_nodes):
        is_bot = 1 if random.random() < 0.20 else 0
        y_labels.append(is_bot)
        
        if is_bot:
            x_features.append([random.uniform(0, 0.2), random.uniform(0.8, 1.0), random.uniform(0, 0.1)])
        else:
            x_features.append([random.uniform(0.1, 1.0), random.uniform(0.1, 0.5), random.uniform(0.1, 1.0)])
            
    x_tensor = torch.tensor(x_features, dtype=torch.float)
    y_tensor = torch.tensor(y_labels, dtype=torch.long)
    
    edges = list(G.edges)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_index = torch.cat([edge_index, edge_index[[1, 0]]], dim=1)
    
    data = Data(x=x_tensor, edge_index=edge_index, y=y_tensor)
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[:int(0.6 * num_nodes)] = True
    data.train_mask = train_mask
    
    return G, data

# 3. Training Loop
def train_model(data, device):
    model = GCN(hidden_channels=16).to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = torch.nn.CrossEntropyLoss()

    model.train()
    for epoch in range(150): 
        optimizer.zero_grad()
        # Unpack the two returned values
        out, _ = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        
    return model

# 4. Matrix Computation Helper
def compute_graph_matrices(G, num_nodes=5):
    # We extract a small 5-node subgraph so the matrices are small enough to read
    sub_nodes = list(G.nodes)[:num_nodes]
    sub_G = G.subgraph(sub_nodes)
    
    adj_matrix = nx.adjacency_matrix(sub_G).todense()
    inc_matrix = nx.incidence_matrix(sub_G).todense()
    # Degree matrix is a diagonal matrix of node degrees
    deg_matrix = np.diag([d for n, d in sub_G.degree()])
    lap_matrix = nx.laplacian_matrix(sub_G).todense()
    
    return adj_matrix, inc_matrix, deg_matrix, lap_matrix