# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

from deap import base, algorithms, creator, tools
import algelitism
from graph_show import show_graph, show_ships
import random
import matplotlib.pyplot as plt
import numpy as np

# Constants determining the size of the field and the number of ships
POLE_SIZE = 7
SHIPS = 10
LENGTH_CHROM = 3 * SHIPS                                                            # The length of the chromosome to be optimized (each ship is described by three numbers)
POPULATION_SIZE = 200                                                               # Number of individuals in a population
P_CROSSOVER = 0.9                                                                   # Probability of crossing
P_MUTATION = 0.2                                                                    # Mutation probability
MAX_GENERATIONS = 50                                                                # Maximum number of generations
HALL_OF_FAME_SIZE = 1                                                               # Number of top individuals retained in the Hall of Fame

hof = tools.HallOfFame(HALL_OF_FAME_SIZE)                                           # Creating a facility to store the best individuals

RANDOM_SEED = 42
random.seed(RANDOM_SEED)                                                            # Initializing the random number generator for reproducibility

# Creating classes for evaluation and creating individuals
creator.create("FitnessMin", base.Fitness, weights = (-1.0,))                       # Minling task (less adaptation is better)
creator.create("Individual", list, fitness = creator.FitnessMin)                    # The individual will be a list

# Function for randomly generating a chromosome
def randomShip(total):
    ships = []
    for n in range(total):
        # Each ship is represented by three numbers (X position, Y position, orientation)
        ships.extend([random.randint(1, POLE_SIZE), random.randint(1, POLE_SIZE), random.randint(0, 1)])
    return creator.Individual(ships)

# Initialization of the Genetic Algorithm Toolkit
toolbox = base.Toolbox()
toolbox.register("randomShip", randomShip, SHIPS)                                   # Registering a function to create a ship
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.randomShip)   # Registering a function to create a population

# Creating an initial population
population = toolbox.populationCreator(n = POPULATION_SIZE)

# Fitness evaluation function for each individual (i.e. ship)
def shipsFitness(individual):
    # Ship types: 4, 3, 3, 2, 2, 2, 1, 1, 1, 1
    type_ship = [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]

    inf = 1000
    P0 = np.zeros((POLE_SIZE, POLE_SIZE))                                           # Empty field
    P = np.ones((POLE_SIZE + 6, POLE_SIZE + 6)) * inf                               # Working field with reserve
    P[1:POLE_SIZE + 1, 1 : POLE_SIZE + 1] = P0                                      # Filling the area corresponding to the field

    th = 0.2
    h = np.ones((3, 6)) * th                                                        # For horizontal ships
    ship_one = np.ones((1, 4))                                                      # Unit length of a ship
    v = np.ones((6, 3)) * th                                                        # For vertical ships

    # Placing ships on the field
    for *ship, t in zip(*[iter(individual)] * 3, type_ship):
        if ship[-1] == 0:                                                           # Horizontal ship
            sh = np.copy(h[:, : t + 2])                                             # Create a copy of the template
            sh[1, 1 :t + 1] = ship_one[0, :t]                                       # Placing a ship on the field
            P[ship[0] - 1 :ship[0] + 2, ship[1] - 1 :ship[1] + t + 1] += sh         # Placement on the field
        else:                                                                       # Vertical ship
            sh = np.copy(v[:t + 2, :])                                              # Copy the template
            sh[1 :t + 1, 1] = ship_one[0, :t]                                       # Ship placement
            P[ship[0]-1 :ship[0] + t + 1, ship[1] - 1 :ship[1] + 2] += sh           # Placement on the field

    # Fitness score is the sum of the values ​​in the field
    s = np.sum(P[np.bitwise_and(P > 1, P < inf)])                                   # Calculating the values ​​in the field
    s += np.sum(P[P > inf + th * 4])                                                # Additional verification

    return s,                                                                       # Return the result as a tuple

# Mutation function for ships
def mutShips(individual, indpb):
    for i in range(len(individual)):
        if random.random() < indpb:
            individual[i] = random.randint(0, 1) if (i+1) % 3 == 0 else random.randint(1, POLE_SIZE)
    return individual,

# Registration of operations for the genetic algorithm
toolbox.register("evaluate", shipsFitness)                                          # Grade
toolbox.register("select", tools.selTournament, tournsize = 3)                      # Selection with a tournament
toolbox.register("mate", tools.cxTwoPoint)                                          # Crossing (two-point)
toolbox.register("mutate", mutShips, indpb = 1.0 / LENGTH_CHROM)                    # Mutation

# Population statistics
stats = tools.Statistics(lambda ind: ind.fitness.values)
stats.register("min", np.min)                                                       # Minimum fitness
stats.register("avg", np.mean)                                                      # Average fitness

# Function for displaying ships on a chart
def show(ax):
    ax.clear()
    show_ships(ax, hof.items[0], POLE_SIZE)                                         # Displaying the best individual

    plt.draw()
    plt.gcf().canvas.flush_events()

# Enabling interactive mode to display the process
plt.ion()
fig, ax = plt.subplots()
fig.set_size_inches(6, 6)

ax.set_xlim(-2, POLE_SIZE + 3)
ax.set_ylim(-2, POLE_SIZE + 3)

# Running a genetic algorithm with elitism
population, logbook = algelitism.eaSimpleElitism(
    population, 
    toolbox,
    cxpb = P_CROSSOVER,
    mutpb = P_MUTATION,
    ngen = MAX_GENERATIONS,
    halloffame = hof,
    stats = stats,
    callback = (show, (ax, )),                                                      # Updating the schedule after each generation
    verbose = True
)

maxFitnessValues, meanFitnessValues = logbook.select("min", "avg")

best = hof.items[0]
print(best)                                                                         # The best individual output

# Turn off interactive mode and show the graph
plt.ioff()
plt.show()

# If you want to display the fitness graph, uncomment
# plt.plot(maxFitnessValues, color = 'red')
# plt.plot(meanFitnessValues, color = 'green')
# plt.xlabel('Generation')
# plt.ylabel('Max/average fitness')
# plt.title('Dependence of maximum and average fitness on generation')
# plt.show()