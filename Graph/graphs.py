# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

class GraphColoringProblem:
    # This class encapsulates the graph coloring problem.
    def __init__(self, graph, hardConstraintPenalty):
        # :param graph: the NetworkX graph to color
        # :param hardConstraintPenalty: penalty for violating a hard constraint (coloring violation)
        # Initializing instance variables:
        self.graph = graph
        self.hardConstraintPenalty = hardConstraintPenalty

        # List of nodes in the graph
        self.nodeList = list(self.graph.nodes)

        # Node adjacency matrix
        # matrix[i,j] is '1' if nodes i and j are connected, or '0' otherwise
        self.adjMatrix = nx.adjacency_matrix(graph).todense()

    def __len__(self):
        # :return: number of nodes in the graph
        return nx.number_of_nodes(self.graph)

    def getCost(self, colorArrangement):
        # Calculates the cost of the proposed coloring
        # :param colorArrangement: a list of integers representing the proposed coloring for the nodes,
        # one color for each node in the graph
        # :return: calculated cost of coloring
        return self.hardConstraintPenalty * self.getViolationsCount(colorArrangement) + self.getNumberOfColors(colorArrangement)

    def getViolationsCount(self, colorArrangement):
        # Calculates the number of violations in the proposed coloring. Each pair of connected nodes
        # with the same color is considered a violation.
        # :param colorArrangement: a list of integers representing the proposed coloring for the nodes,
        # one color for each node in the graph
        # :return: the calculated value
        if len(colorArrangement) != self.__len__():
            raise ValueError("The size of the coloring should be equal to", self.__len__())

        violations = 0

        # Iterate over each pair of nodes and check if they are connected AND have the same color.
        for i in range(len(colorArrangement)):
            for j in range(i + 1, len(colorArrangement)):
                if self.adjMatrix[i, j]:    # These nodes are connected
                    if colorArrangement[i] == colorArrangement[j]:
                        violations += 1

        return violations

    def getNumberOfColors(self, colorArrangement):
        # Returns the number of different colors in the given coloring.
        # :param colorArrangement: a list of integers representing the proposed coloring for the nodes,
        # one color for each node in the graph
        # :return: number of different colors
        return len(set(colorArrangement))

    def plotGraph(self, colorArrangement):
        # Constructs a graph with nodes colored according to the suggested coloring.
        # :param colorArrangement: a list of integers representing the proposed coloring for the nodes,
        # one color for each node in the graph
        if len(colorArrangement) != self.__len__():
            raise ValueError("The size of the color list must be equal to ", self.__len__())

        # Create a list of unique colors in a coloring book
        colorList = list(set(colorArrangement))

        # Create corresponding colors for integers in the color list
        colors = plt.cm.rainbow(np.linspace(0, 1, len(colorList)))

        # Iterate over the nodes and assign each one a corresponding color.
        colorMap = []
        for i in range(self.__len__()):
            color = colors[colorList.index(colorArrangement[i])]
            colorMap.append(color)

        # Construct a graph with node labels and corresponding colors
        nx.draw_kamada_kawai(self.graph, node_color = colorMap, with_labels = True)
        #nx.draw_circular(self.graph, node_color = color_map, with_labels = True)

        return plt

def main():
    # Create an instance of the Petersen graph problem
    gcp = GraphColoringProblem(nx.petersen_graph(), 10)

    # Generate a random solution using up to 5 different colors
    solution = np.random.randint(5, size = len(gcp))

    print("Solution = ", solution)
    print("Number of colors = ", gcp.getNumberOfColors(solution))
    print("Number of violations = ", gcp.getViolationsCount(solution))
    print("Cost = ", gcp.getCost(solution))

    plot = gcp.plotGraph(solution)
    plot.show()

if __name__ == "__main__":
    main()