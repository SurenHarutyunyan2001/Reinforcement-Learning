import math
import random

class MCTSNode:
    def __init__(self, stones: int, parent: "MCTSNode" = None, move: list[int] = None):
        self.stones: int = stones                                                               # Current number of stones
        self.parent: MCTSNode = parent                                                          # Parent
        self.move: list[int] = move                                                             # What move led here ?
        self.children: list[MCTSNode] = []                                                      # Child nodes
        self.wins: int = 0                                                                      # Victories
        self.visits: int = 0                                                                    # Number of simulations
        self.untried_moves: list[int] = list(range(1, min(4, stones + 1)))                      # Possible moves

    def is_terminal(self) -> bool:
        # Checking if the game is over (no stones)
        return self.stones == 0

    def fully_expanded(self) -> bool:
        # Checking whether all moves from a node have already been used
        return len(self.untried_moves) == 0

    def expand(self) -> "MCTSNode":
        # Expanding a node: creating a new child for one unused move
        move: int = self.untried_moves.pop()                                                    # Dem last available move
        next_stones: int = self.stones - move
        child: MCTSNode = MCTSNode(next_stones, parent = self, move = move)
        self.children.append(child)
        return child

    def update(self, result: int) -> None:
        # Updating node statistics after simulation
        # :param result: 1 — win, 0 — loss
        self.visits += 1
        self.wins += result

    def best_child(self, c_param: float = 1.4) -> "MCTSNode":
        # Selecting the best child using the UCB1 formula
        # :param c_param: balance coefficient between research and exploitation

        def ucb1(child: MCTSNode) -> float:
            exploitation = child.wins / child.visits
            exploration = c_param * math.sqrt(math.log(self.visits) / child.visits)
            return exploitation + exploration

        best: MCTSNode = self.children[0]
        best_value: float = ucb1(best)

        for child in self.children[1:]:
            value: float = ucb1(child)
            if value > best_value:
                best = child
                best_value = value

        return best

def simulate_random_game(stones: int) -> int:
    # Simulate a random game until the end
    player: int = 0                                                                             # We start with player number 0 (this is the "current player")
    while stones > 0:
        move: int = random.randint(1, min(3, stones))
        stones -= move
        player = 1 - player                                                                     # Change the player: if it was 0, it will become 1 and vice versa
    return player                                                                               # Return the one who did not make the last move, i.e. the winner

def mcts(root: MCTSNode, iterations: int) -> int:
    # The basic Monte Carlo Tree Search algorithm
    # :param root: the root of the tree (current state)
    # :param iterations: number of simulations
    # :return: best move, by number of visits
    for _ in range(iterations):
        node: MCTSNode = root

        # 1. Selection
        while not node.is_terminal() and node.fully_expanded():
            node = node.best_child()

        # 2. Expansion
        if not node.is_terminal() and not node.fully_expanded():
            node = node.expand()

        # 3. Simulation
        result_player: int = simulate_random_game(node.stones)

        # 4. Backpropagation
        current: MCTSNode = node
        while current:
            current.update(1 if result_player == 0 else 0)
            result_player = 1 - result_player
            current = current.parent

    # Selecting the child with the most visits
    most_visited: MCTSNode = root.children[0]
    for child in root.children[1:]:
        if child.visits > most_visited.visits:
            most_visited = child
    return most_visited.move if most_visited.move is not None else 1

def play_bache_game(total_stones: int = 10) -> None:
    # Game Loop: MCTS vs. Random Player
    # param total_stones: starting number of stones

    player: int = 0                                                                             # 0 - MCTS, 1 - random player
    stones: int = total_stones
    turn: int = 1
    while stones > 0:
        print(f"\nMove {turn}. There are stones left: {stones}")
        if player == 0:
            root: MCTSNode = MCTSNode(stones)
            move: int = mcts(root, 1000)
            print(f"MCTS takes {move}")
        else:
            move: int = random.randint(1, min(3, stones))
            print(f"A random player takes {move}")
        stones -= move
        player = 1 - player
        turn += 1
    winner: str = "MCTS" if player == 1 else "Random player"
    print(f"\nWon: {winner}")

play_bache_game(21)