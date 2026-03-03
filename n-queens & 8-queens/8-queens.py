import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

class NQueensProblem:
    # This class encapsulates the N-queens problem.
    def __init__(self, numOfQueens):
        # param numOfQueens: the number of queens in the problem
        self.numOfQueens = numOfQueens

    def __len__(self):
        return self.numOfQueens

    def getViolationsCount(self, positions):
        # Calculates the number of violations in a given solution
        # Since the input contains unique column indices for each row, 
        # violations in rows and columns are impossible. We only need to count the violations on the diagonals.
        # param positions: list of indices corresponding to the positions of the queens in each row
        # return: calculated value of violations

        if len(positions) != self.numOfQueens:
            raise ValueError("The size of the list of positions must be equal to", self.numOfQueens)

        violations = 0

        # Iterate over each pair of queens and check if they are on the same diagonal
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                # The first queen in a pair
                column1 = i
                row1 = positions[i]

                # The second queen in a pair
                column2 = j
                row2 = positions[j]

                # Diagonal threat check for the current pair
                if abs(column1 - column2) == abs(row1 - row2):
                    violations += 1
        return violations

    def plotBoard(self, positions):
        # Draws the positions of the queens on the board according to the given solution
        # param positions: list of indices corresponding to the positions of the queens in each row.
        if len(positions) != self.numOfQueens:
            raise ValueError("The size of the list of positions must be equal to", self.numOfQueens)

        fig, ax = plt.subplots()

        # Start with the squares of the board
        board = np.zeros((self.numOfQueens, self.numOfQueens))
        # Change the color of every second square
        board[::2, 1::2] = 1
        board[1::2, ::2] = 1

        # Draw squares with two colors
        ax.imshow(board, interpolation = 'none', cmap = mpl.colors.ListedColormap(['#ffc794', '#4c2f27']))

        # Read the image of the queen and give it a size equal to 70% of the size of the square
        queenThumbnail = plt.imread('queen-thumbnail.png')
        thumbnailSpread = 0.70 * np.array([-1, 1, -1, 1]) / 2                           # Spread this is [left, right, lower, upper borders]

        # Iterate over the queen positions - i is the row, j is the column
        for i, j in enumerate(positions):
            # Place the queen miniature on the corresponding square
            ax.imshow(queenThumbnail, extent = [j, j, i, i] + thumbnailSpread)

        # Display row and column indices
        ax.set(xticks = list(range(self.numOfQueens)), yticks = list(range(self.numOfQueens)))

        ax.axis('image')                                                                # Scale the graph so that it is square

        return plt

def main():
    # Creating a task instance
    nQueens = NQueensProblem(8)

    # Known correct solution
    #solution = [5, 0, 4, 1, 7, 2, 6, 3]

    # Decision with 3 violations
    solution = [1, 2, 7, 5, 0, 3, 4, 6]

    print("Number of violations= ", nQueens.getViolationsCount(solution))

    plot = nQueens.plotBoard(solution)
    plot.show()

if __name__ == "__main__":
    main()