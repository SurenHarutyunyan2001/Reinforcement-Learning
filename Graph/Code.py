# Установите старую версию numpy (например, 1.21.0), где np.bool8 поддерживается:
# pip install numpy==1.21.0

from deap import base, creator, tools
import random
import numpy
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import elitism
import graphs

HARD_CONSTRAINT_PENALTY = 10                            # Penalty coefficient for violation of a hard limit
POPULATION_SIZE = 100
P_CROSSOVER = 0.9                                       # Crossing-over probability
P_MUTATION = 0.1                                        # Probability of mutation of an individual
MAX_GENERATIONS = 100
HALL_OF_FAME_SIZE = 5
MAX_COLORS = 10

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

toolbox = base.Toolbox()

# Create an instance of the graph coloring problem that will be used
gcp = graphs.GraphColoringProblem(nx.petersen_graph(), HARD_CONSTRAINT_PENALTY)
#gcp = graphs.GraphColoringProblem(nx.mycielski_graph(5), HARD_CONSTRAINT_PENALTY)

# Define one goal: maximizing fitness
creator.create("FitnessMin", base.Fitness, weights = (-1.0,))

# Create an Individual class based on a list
creator.create("Individual", list, fitness = creator.FitnessMin)

# Create an operator that randomly returns an integer in the range of valid colors
toolbox.register("Integers", random.randint, 0, MAX_COLORS - 1)

# Create an operator to create individuals that populate the Individual instance
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.Integers, len(gcp))

# Create an operator to create a population that generates a list of individuals
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Fitness calculation: the cost of the proposed solution
def getCost(individual):
    return gcp.getCost(individual),

toolbox.register("evaluate", getCost)

# Genetic operators
toolbox.register("select", tools.selTournament, tournsize = 2)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutUniformInt, low = 0, up = MAX_COLORS - 1, indpb = 1.0 / len(gcp))

def main():
    # Create the initial population (generation 0)
    population = toolbox.populationCreator(n = POPULATION_SIZE)

    # Preparing a statistics object
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", numpy.min)
    stats.register("avg", numpy.mean)

    # Determine the object of the Hall of Fame
    hof = tools.HallOfFame(HALL_OF_FAME_SIZE)

    # Implementing a genetic algorithm with elitism
    population, logbook = elitism.eaSimpleWithElitism(
        population, 
        toolbox, 
        cxpb = P_CROSSOVER, 
        mutpb = P_MUTATION,
        ngen = MAX_GENERATIONS, 
        stats = stats, 
        halloffame = hof, 
        verbose = True
    )

    # Display information about the best solution
    best = hof.items[0]
    print("-- Best individual = ", best)
    print("-- Better fitness = ", best.fitness.values[0])
    print("Number of colors = ", gcp.getNumberOfColors(best))
    print("Number of violations= ", gcp.getViolationsCount(best))
    print("Cost = ", gcp.getCost(best))

    # Build a graph for the best solution
    plt.figure(1)
    gcp.plotGraph(best)

    # Extracting statistics
    minFitnessValues, meanFitnessValues = logbook.select("min", "avg")

    # Plotting a statistics graph
    plt.figure(2)
    sns.set_style("whitegrid")
    plt.plot(minFitnessValues, color = 'red')
    plt.plot(meanFitnessValues, color = 'green')
    plt.xlabel('Generation')
    plt.ylabel('Min / Average Fitness')
    plt.title('Min and Average Fitness over Generations')

    plt.show()

if __name__ == "__main__":
    main()