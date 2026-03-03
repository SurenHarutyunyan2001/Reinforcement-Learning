# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

from deap import base, algorithms
from deap import creator
from deap import tools
from matplotlib.lines import Line2D
import random
import matplotlib.pyplot as plt
import numpy as np

# Distance matrix between vertices (D)
inf = 100
D = ((0, 3, 1, 3, inf, inf),
     (3, 0, 4, inf, inf, inf),
     (1, 4, 0, inf, 7, 5),
     (3, inf, inf, 0, inf, 2),
     (inf, inf, 7, inf, 0, 4),
     (inf, inf, 5, 2, 4, 0))

startV = 0                                                                                                      # Starting peak
LENGTH_D = len(D)                                                                                               # Number of vertices
LENGTH_CHROM = len(D)*len(D[0])                                                                                 # Chromosome length (total number of possible connections between nodes)
POPULATION_SIZE = 500                                                                                           # Number of individuals in a population
P_CROSSOVER = 0.9                                                                                               # Probability of crossing
P_MUTATION = 0.1                                                                                                # Probability of mutation of an individual
MAX_GENERATIONS = 30                                                                                            # Maximum number of generations
HALL_OF_FAME_SIZE = 1                                                                                           # Hall of Fame size (for elitism)

hof = tools.HallOfFame(HALL_OF_FAME_SIZE)                                                                       # Creating an object to store best practices

RANDOM_SEED = 42
random.seed(RANDOM_SEED)                                                                                        # Setting a fixed initial state for the random number generator

# Creating a structure for describing the minimization problem
creator.create("FitnessMin", base.Fitness, weights = (-1.0,))                                                   # Minimization of the objective function
creator.create("Individual", list, fitness = creator.FitnessMin)                                                # Creation of the "Individual" structure

toolbox = base.Toolbox()                                                                                        # Creating a toolkit for a genetic algorithm
toolbox.register("randomOrder", random.sample, range(LENGTH_D), LENGTH_D)                                       # Generating random vertex orders
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.randomOrder, LENGTH_D)      # Creation of individuals
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)                        # Population creation

population = toolbox.populationCreator(n = POPULATION_SIZE)                                                     # Creating an initial population

# Function for calculating the "cost" (fitness) of a path using Dijkstra's algorithm
def dikstryFitness(individual):
    s = 0                                                                                                       # Initialization of path cost
    for n, path in enumerate(individual):                                                                       # For every path
        path = path[:path.index(n) + 1]                                                                         # Processing the path to the current vertex

        si = startV                                                                                             # Initial peak
        for j in path:                                                                                          # Walk along all the peaks of the path
            s += D[si][j]                                                                                       # Sum the distances
            si = j                                                                                              # Navigate along the path

    return s,                                                                                                   # Return the path cost as a tuple (for DEAP compatibility)

# Function for crossing over paths
def cxOrdered(ind1, ind2):
    for p1, p2 in zip(ind1, ind2):
        tools.cxOrdered(p1, p2)                                                                                 # Using the cxOrdered operator to exchange orders

    return ind1, ind2                                                                                           # Returning the modified individuals

# Function for mutation (mixing indices in a path)
def mutShuffleIndexes(individual, indpb):
    for ind in individual:
        tools.mutShuffleIndexes(ind, indpb)                                                                     # Shuffling indices

    return individual,                                                                                          # Returning the modified individual

# Registering functions in the tool
toolbox.register("evaluate", dikstryFitness)                                                                    # Registering a function for fitness evaluation
toolbox.register("select", tools.selTournament, tournsize = 3)                                                  # Tournament selection
toolbox.register("mate", cxOrdered)                                                                             # Crossbreeding
toolbox.register("mutate", mutShuffleIndexes, indpb = 1.0 / LENGTH_CHROM / 10)                                  # Mutation

# Statistics: Minimum and Average Fitness Values
stats = tools.Statistics(lambda ind: ind.fitness.values)
stats.register("min", np.min)
stats.register("avg", np.mean)

# Execution of the genetic algorithm
population, logbook = algorithms.eaSimple(
    population, 
    toolbox,
    cxpb = P_CROSSOVER / LENGTH_D,                                                                              # Normalizing the probability of crossing over by chromosome length
    mutpb = P_MUTATION / LENGTH_D,                                                                              # Normalizing the probability of mutation by chromosome length
    ngen = MAX_GENERATIONS,                                                                                     # Number of generations
    halloffame = hof,                                                                                           # Use of the Hall of Fame
    stats = stats,                                                                                              # Statistics
    verbose = True
)                                                                                                               # Outputting information in progress

# Extracting maximum and average fitness data
maxFitnessValues, meanFitnessValues = logbook.select("min", "avg")

# Finding the best solution
best = hof.items[0]
print(best)

# Vertex coordinates for the graph
vertex = ((0, 1), (1, 1), (0.5, 0.8), (0.1, 0.5), (0.8, 0.2), (0.4, 0))

# List of coordinates for the x and y axes
vx = [v[0] for v in vertex]
vy = [v[1] for v in vertex]

# Function for displaying a graph
def show_graph(ax, best):
    # Displaying lines between vertices
    ax.add_line(Line2D((vertex[0][0], vertex[1][0]), (vertex[0][1], vertex[1][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[0][0], vertex[2][0]), (vertex[0][1], vertex[2][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[0][0], vertex[3][0]), (vertex[0][1], vertex[3][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[1][0], vertex[2][0]), (vertex[1][1], vertex[2][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[2][0], vertex[5][0]), (vertex[2][1], vertex[5][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[2][0], vertex[4][0]), (vertex[2][1], vertex[4][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[3][0], vertex[5][0]), (vertex[3][1], vertex[5][1]), color = '#aaa'))
    ax.add_line(Line2D((vertex[4][0], vertex[5][0]), (vertex[4][1], vertex[5][1]), color = '#aaa'))

    startV = 0  
    # Mapping the path of the best individual
    for i, v in enumerate(best):
        if i == 0:
            continue

        prev = startV
        v = v[: v.index(i) + 1]
        for j in v:
            ax.add_line(Line2D((vertex[prev][0], vertex[j][0]), (vertex[prev][1], vertex[j][1]), color = 'r'))
            prev = j

    ax.plot(vx, vy, ' ob', markersize = 15)                                                                     

# Plotting a graph of fitness versus generation
plt.plot(maxFitnessValues, color = 'red')
plt.plot(meanFitnessValues, color = 'green')
plt.xlabel('Generation')
plt.ylabel('Max/average fitness')
plt.title('Dependence of maximum and average fitness on generation')

# Plotting a route schedule
fig, ax = plt.subplots()
show_graph(ax, best)
plt.show()