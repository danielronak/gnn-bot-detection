import streamlit as st
import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from gnn_model import generate_synthetic_social_network, train_model, compute_graph_matrices

st.set_page_config(layout="wide", page_title="GNN Bot Detector & Mechanics")

st.title("🛡️ Social Network Bot Detection & GNN Mechanics")

# Sidebar
st.sidebar.header("Network Parameters")
num_nodes = st.sidebar.slider("Number of Users (Nodes)", min_value=30, max_value=300, value=100)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if st.button("Generate Network & Run Analysis", type="primary"):
    with st.spinner("Processing on GPU..."):
        
        G, data = generate_synthetic_social_network(num_nodes)
        model = train_model(data, device)
        
        model.eval()
        with torch.no_grad():
            data = data.to(device)
            # Fetch both predictions and node embeddings
            out, embeddings = model(data.x, data.edge_index)
            pred = out.argmax(dim=1).cpu().numpy()
            embeddings_cpu = embeddings.cpu().numpy()
        
        st.divider()
        st.header("Part 1: Network Visualization")
        
        col1, col2 = st.columns(2)
        pos = nx.spring_layout(G, seed=42)
        
        with col1:
            st.subheader("Actual Ground Truth")
            fig1, ax1 = plt.subplots(figsize=(6, 6))
            color_map_true = ['#2ecc71' if label == 0 else '#e74c3c' for label in data.y.cpu().numpy()]
            nx.draw(G, pos, node_color=color_map_true, node_size=80, ax=ax1)
            st.pyplot(fig1)

        with col2:
            st.subheader("GNN Predictions")
            fig2, ax2 = plt.subplots(figsize=(6, 6))
            color_map_pred = ['#2ecc71' if label == 0 else '#e74c3c' for label in pred]
            nx.draw(G, pos, node_color=color_map_pred, node_size=80, ax=ax2)
            st.pyplot(fig2)

        st.divider()
        st.header("Part 2: GNN Mechanics & Mathematics")

        # REQUIREMENT 1 & 2
        st.subheader("1 & 2. Nodes, Edges, and Features")
        st.markdown("""
        * **Nodes:** Individual accounts in the social network.
        * **Edges:** "Follows" or "Friends" relationships connecting two accounts.
        * **Node Features (x):** A 3D vector containing `[Account Age, Following Count, Follower Count]`.
        * **Edge Features (e):** Unweighted in this model (binary connection). Could be enhanced to include interaction frequency or message count.
        """)

        # REQUIREMENT 3
        st.subheader("3. Graph Matrices (Showing a 5-Node Subgraph)")
        st.write("To make the math readable, we compute the matrices for just the first 5 nodes (Nodes 0 to 4).")
        adj, inc, deg, lap = compute_graph_matrices(G, num_nodes=5)
        
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        with m_col1:
            st.markdown("**Adjacency Matrix (A)**")
            st.dataframe(adj)
        with m_col2:
            st.markdown("**Degree Matrix (D)**")
            st.dataframe(deg)
        with m_col3:
            st.markdown("**Laplacian Matrix (L = D - A)**")
            st.dataframe(lap)
        with m_col4:
            st.markdown("**Incidence Matrix (I)**")
            st.dataframe(inc)

        # REQUIREMENT 4
        st.subheader("4. Computational Graph & Node Embedding (Target: Node 0)")
        
        c_col1, c_col2 = st.columns([1, 1])
        with c_col1:
            st.write("**Computational Graph (2-hop Ego Graph)**")
            st.write("Because our GCN has 2 layers, Node 0 updates its state by aggregating information from its immediate neighbors (1-hop), who in turn aggregated from their neighbors (2-hop).")
            
            # Extract computational graph (radius 2 for 2 GCN layers)
            ego_G = nx.ego_graph(G, 0, radius=2)
            
            fig3, ax3 = plt.subplots(figsize=(5, 5))
            ego_pos = nx.spring_layout(ego_G, seed=42)
            
            # Color target node differently
            ego_colors = ['#f39c12' if node == 0 else '#3498db' for node in ego_G.nodes()]
            nx.draw(ego_G, ego_pos, node_color=ego_colors, with_labels=True, font_color='white', node_size=400, ax=ax3)
            st.pyplot(fig3)

        with c_col2:
            st.write("**Target Node Feature Vector (Input)**")
            input_features = data.x[0].cpu().numpy()
            st.code(f"x_0 = {np.array2string(input_features, precision=4)}", language="python")
            
            st.write("**Resulting Node Embedding (Hidden Layer Output)**")
            st.write("After passing through the first Graph Convolution layer (`conv1`), the initial 3 features are mapped into a 16-dimensional dense embedding based on both Node 0's features AND its neighbors' features.")
            
            node_0_embedding = embeddings_cpu[0]
            st.code(f"h_0 = {np.array2string(node_0_embedding, precision=4, separator=', ')}", language="python")