from deap import base
from deap import creator
from deap import tools
from deap import algorithms
import random
import numpy
import matplotlib.pyplot as plt
import seaborn as sns

# Length of the bit string to be optimized
ONE_MAX_LENGTH = 100

POPULATION_SIZE = 200                                                                       # Population size
P_CROSSOVER = 0.9                                                                           # Probability of crossing
P_MUTATION = 0.1                                                                            # Mutation probability
MAX_GENERATIONS = 50                                                                        # Maximum number of generations
HALL_OF_FAME_SIZE = 10                                                                     

# Set random seed for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

toolbox = base.Toolbox()

# Operator that randomly returns 0 or 1
toolbox.register("zeroOrOne", random.randint, 0, 1)

# Define a strategy for maximizing fitness
creator.create("FitnessMax", base.Fitness, weights = (1.0,))

# Create an Individual class that inherits from list
creator.create("Individual", list, fitness = creator.FitnessMax)

# Create an operation for generating individuals
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.zeroOrOne, ONE_MAX_LENGTH)

# Create a population generation operation
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Fitness function: sums up the number of units in an individual
def oneMaxFitness(individual):
    return sum(individual),                                                                 # Returning a tuple

toolbox.register("evaluate", oneMaxFitness)

# Genetic algorithm operators
toolbox.register("select", tools.selTournament, tournsize = 3)                              # Tournament selection

toolbox.register("mate", tools.cxOnePoint)                                                  # One-point cross

toolbox.register("mutate", tools.mutFlipBit, indpb = 1.0 / ONE_MAX_LENGTH)                  # Bitwise mutation

def main():
    # Creating an initial population
    population = toolbox.populationCreator(n = POPULATION_SIZE)

    # Create an object for collecting statistics
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", numpy.max)
    stats.register("avg", numpy.mean)

    # Creating a Hall of Fame
    hof = tools.HallOfFame(HALL_OF_FAME_SIZE)

    # Launching a genetic algorithm with the addition of a hall of fame.
    population, logbook = algorithms.eaSimple(
        population, 
        toolbox, 
        cxpb = P_CROSSOVER, 
        mutpb = P_MUTATION,
        ngen = MAX_GENERATIONS, 
        stats = stats, 
        halloffame = hof, 
        verbose = True
    )

    # Displaying information about the Hall of Fame
    print("Hall of Fame Individuals = ", *hof.items, sep = "\n")
    print("Best Ever Individual = ", hof.items[0])

    # Extracting statistics
    maxFitnessValues, meanFitnessValues = logbook.select("max", "avg")

    # Displaying statistics as a graph
    sns.set_style("Whitegrid")
    plt.plot(maxFitnessValues, color = 'red')
    plt.plot(meanFitnessValues, color = 'green')
    plt.xlabel('Generation')
    plt.ylabel('Max / Average Fitness')
    plt.title('Max and Average Fitness over Generations')
    plt.show()

if __name__ == "__main__":
    main()