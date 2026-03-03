from deap import base
from deap import creator
from deap import tools
from deap import algorithms
import random
import numpy
import matplotlib.pyplot as plt
import seaborn as sns

ONE_MAX_LENGTH = 100            # Length of the bit string to be optimized
POPULATION_SIZE = 200           # Population size
P_CROSSOVER = 0.9               # Crossover probability
P_MUTATION = 0.1                # Mutation probability
MAX_GENERATIONS = 50            # Maximum number of generations

# Setting the seed for the random number generator for reproducibility
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Creating a tool container
toolbox = base.Toolbox()

# Operator that randomly returns 0 or 1
toolbox.register("zeroOrOne", random.randint, 0, 1)

# Definition of the fitness function (maximization)
creator.create("FitnessMax", base.Fitness, weights = (1.0,))

# Creating an "Individual" class that inherits from list
creator.create("Individual", list, fitness = creator.FitnessMax)

# Individual creation operator that fills the Individual object with random 0s and 1s
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.zeroOrOne, ONE_MAX_LENGTH)

# Population creation operator - list of individuals
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Fitness evaluation function (counts the number of units in an individual)
def oneMaxFitness(individual):
    return sum(individual),  

# Registering the evaluation function
toolbox.register("evaluate", oneMaxFitness)

# Selection Operator - Tournament Selection (Tournament Size 3)
toolbox.register("select", tools.selTournament, tournsize = 3)

# Single-point crossover operator
toolbox.register("mate", tools.cxOnePoint)

# Mutation operator (bit inversion with probability 1/individual length)
toolbox.register("mutate", tools.mutFlipBit, indpb = 1.0 / ONE_MAX_LENGTH)

def main():
    # Creating an initial population
    population = toolbox.populationCreator(n = POPULATION_SIZE)

    # Creating an object for collecting statistics
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", numpy.max)
    stats.register("avg", numpy.mean)

    # Running the genetic algorithm
    population, logbook = algorithms.eaSimple(
        population, 
        toolbox, 
        cxpb = P_CROSSOVER, 
        mutpb = P_MUTATION, 
        ngen = MAX_GENERATIONS,
        stats = stats, 
        verbose = True
    )

    # Extracting maximum and average fitness data
    maxFitnessValues, meanFitnessValues = logbook.select("max", "avg")

    sns.set_style("whitegrid")
    plt.plot(maxFitnessValues, color = 'red', label = 'Max. fitness')
    plt.plot(meanFitnessValues, color = 'green', label = 'Average fitness')
    plt.xlabel('Generation')
    plt.ylabel('Fitness')
    plt.title('Maximum and average fitness across generations')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()