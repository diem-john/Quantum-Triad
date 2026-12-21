import networkx as nx
import geopandas as gpd
from shapely.geometry import Point, LineString
import numpy as np
import pennylane as qml
import torch
from src.grid_geometry import BASE_LAT, BASE_LON, COASTLINE_LON, BUS_IDS, BRANCHES, bus_geometry


class ChiayiMicrogridMapper:
    """Geospatial projection of the IEEE 33-bus system spread across Chiayi County."""

    def __init__(self):
        # Anchor the main substation (Bus 1) inland near Chiayi City
        self.base_lat = BASE_LAT
        self.base_lon = BASE_LON
        # Coastline reference for vulnerability scoring
        self.coastline_lon = COASTLINE_LON

        self.graph = nx.Graph()
        self.bus_coords = {}

    def generate_topology(self):
        """Generates the IEEE 33-bus topology with a realistic geographic spread."""

        self.graph.clear()
        self.bus_coords, exposure = bus_geometry()
        self.graph.add_nodes_from(BUS_IDS)
        for u, v, r, x, b_type in BRANCHES:
            self.graph.add_edge(u, v, R=r, X=x, type=b_type)
        for node, (lon, lat) in self.bus_coords.items():
            self.graph.nodes[node]["geometry"] = Point(lon, lat)
            self.graph.nodes[node]["coastal_exposure"] = exposure[node]

        return gpd.GeoDataFrame(
            [{'bus': k, 'geometry': self.graph.nodes[k]['geometry']} for k in self.graph.nodes()],
            crs="EPSG:4326"
        )

    def extract_spatial_features(self, typhoon_trajectory: LineString):
        """Calculates distance from each bus to the predicted typhoon path in degrees."""
        features = {}
        for node, coords in self.bus_coords.items():
            point = Point(coords[0], coords[1])
            distance = point.distance(typhoon_trajectory)
            features[node] = {'distance_to_eye': distance}
        return features

    def export_edge_index(self):
        """
        Exports the graph topology into a PyTorch Geometric edge_index tensor.
        Required for Graph Neural Network (GATConv) message passing.
        """
        node_mapping = {node: i for i, node in enumerate(self.graph.nodes())}
        edges = [(node_mapping[u], node_mapping[v]) for u, v in self.graph.edges()]

        bidirectional_edges = edges + [(v, u) for u, v in edges]

        edge_index = torch.tensor(bidirectional_edges, dtype=torch.long).t().contiguous()
        return edge_index, node_mapping

    def simulate_typhoon_failures(self, failed_edges):
        """Removes predicted failed lines from the grid topology."""
        post_disaster_grid = self.graph.copy()
        post_disaster_grid.remove_edges_from(failed_edges)
        return post_disaster_grid


class QuantumWalkIslandingMapper:
    """Identifies microgrid islands post-typhoon using Continuous-Time Quantum Walks."""

    def __init__(self, post_disaster_grid: nx.Graph):
        self.grid = post_disaster_grid
        self.n_nodes = len(post_disaster_grid.nodes)

        self.n_qubits = int(np.ceil(np.log2(max(self.grid.nodes()) + 1)))
        if self.n_qubits == 0: self.n_qubits = 1
        self.dev = qml.device('default.qubit', wires=self.n_qubits)

        self.node_to_idx = {node: int(node) for node in self.grid.nodes()}
        self.idx_to_node = {int(node): node for node in self.grid.nodes()}

    def _get_graph_hamiltonian(self):
        """Converts the graph Adjacency matrix into a Quantum Hamiltonian."""
        A = nx.adjacency_matrix(self.grid).todense()
        dim = 2 ** self.n_qubits
        H_matrix = np.zeros((dim, dim))

        node_list = list(self.grid.nodes())
        for i in range(len(node_list)):
            for j in range(len(node_list)):
                idx_i = self.node_to_idx[node_list[i]]
                idx_j = self.node_to_idx[node_list[j]]
                H_matrix[idx_i, idx_j] = A[i, j]

        return qml.pauli_decompose(H_matrix, wire_order=list(range(self.n_qubits)))

    def simulate_ctqw(self, start_node, time_t=5.0):
        """Evolves the quantum walk starting from a specific node."""
        H = self._get_graph_hamiltonian()
        start_idx = self.node_to_idx[start_node]

        @qml.qnode(self.dev)
        def quantum_walk_circuit():
            qml.BasisState(np.array([int(x) for x in format(start_idx, f'0{self.n_qubits}b')]),
                           wires=range(self.n_qubits))
            qml.ApproxTimeEvolution(H, time_t, n=10)
            return qml.probs(wires=range(self.n_qubits))

        return quantum_walk_circuit()

    def identify_islands(self, threshold=1e-5):
        """Reconstructs the islanded microgrids by analyzing wave function spread."""

        # --- THE FIX: CATASTROPHIC COLLAPSE BYPASS ---
        # If 100% of the lines have failed, the Adjacency Matrix is purely zeros.
        # Bypass the Quantum Walk simulator to prevent the pauli_decompose array stack crash.
        if len(self.grid.edges) == 0:
            islands = [{n} for n in self.grid.nodes()]
            return self._format_zones(islands)

        unvisited = set(self.grid.nodes())
        islands = []

        while unvisited:
            start_node = unvisited.pop()
            probs = self.simulate_ctqw(start_node, time_t=10.0)

            island_nodes = set()
            for idx, prob in enumerate(probs):
                if prob > threshold and idx in self.idx_to_node and self.idx_to_node[idx] in self.grid.nodes():
                    island_nodes.add(self.idx_to_node[idx])

            island_nodes.add(start_node)
            islands.append(island_nodes)
            unvisited = unvisited - island_nodes

        return self._format_zones(islands)

    def _format_zones(self, islands):
        microgrid_zones = {}
        for idx, island_nodes in enumerate(islands):
            is_main_grid = 1 in island_nodes
            zone_id = "Main_Grid" if is_main_grid else f"Quantum_Island_{idx}"
            microgrid_zones[zone_id] = {
                'nodes': list(island_nodes),
                'size': len(island_nodes),
                'sub_graph': self.grid.subgraph(island_nodes).copy()
            }
        return microgrid_zones