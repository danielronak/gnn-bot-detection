# 🛡️ GNN Social Bot Detector: Topology-Based Anomaly Detection

This project implements a Graph Convolutional Network (GCN) to solve a complex cybersecurity problem: identifying bot accounts in a social network. 

Traditional machine learning models analyze entities in isolation, relying solely on intrinsic features (e.g., account age, follower count). However, malicious actors can easily manipulate these metrics. This application circumvents feature-spoofing by analyzing the **network topology**—the structural relationships and interaction patterns that are mathematically impossible for bots to effectively fake at scale.

## 🧠 The Intuition: Why GNNs?
In a social graph, bots typically exhibit anomalous connection behaviors. For example, a bot might follow thousands of legitimate users (to feign authenticity) but only be followed back by other bots in a coordinated dense cluster. 



A GNN captures this by utilizing **Message Passing**. In our 2-layer GCN architecture:
1. **1-Hop Neighborhood:** A node aggregates feature data from its immediate neighbors, blending their context with its own.
2. **2-Hop Neighborhood:** The process repeats, allowing the target node to indirectly learn the traits of its "friends of friends." 

This creates a dense **Node Embedding** that represents not just who the user is, but the behavioral neighborhood they inhabit.

## 📐 Mathematical Underpinnings
To process the graph on a GPU, the unstructured network is translated into strict mathematical matrices, which are directly viewable in the app's UI:
* **Adjacency Matrix ($A$):** A binary grid indicating direct connections between nodes.
* **Degree Matrix ($D$):** A diagonal matrix representing the number of connections each node possesses.
* **Laplacian Matrix ($L$):** Computed as $L = D - A$. This matrix is fundamental to spectral graph theory, detailing how information diffuses across the network structure.

The GCN applies the localized first-order approximation of spectral graph convolutions:
$$H^{(l+1)} = \sigma(\tilde{D}^{-\frac{1}{2}}\tilde{A}\tilde{D}^{-\frac{1}{2}}H^{(l)}W^{(l)})$$
Where $\tilde{A}$ is the adjacency matrix with added self-loops, $\tilde{D}$ is the corresponding degree matrix, $H^{(l)}$ represents the node embeddings at layer $l$, and $W^{(l)}$ is the trainable weight matrix.

## 🗂️ Project Structure
* `gnn_model.py`: The PyTorch backend. Handles the generation of the synthetic Barabási–Albert scale-free network, defines the 2-layer GCN architecture, and executes the GPU training loop.
* `app.py`: The Streamlit frontend. Triggers the backend pipeline and maps the resulting multidimensional tensors into interactive visual graphs and matrix dataframes.

## 🚀 Setup & Installation
1. Clone this repository to your local machine.
2. Ensure you have an environment with PyTorch (CUDA-enabled) and standard data science libraries.
3. Install the specific requirements:
```bash
pip install -r requirements.txt