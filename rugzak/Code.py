# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

from deap import base, creator, tools, algorithms
import random
import numpy
import matplotlib.pyplot as plt
import seaborn as sns
import knapsack

# Create an instance of the knapsack problem for use
knapsack = knapsack.Knapsack01Problem()

POPULATION_SIZE = 50
P_CROSSOVER = 0.9                                           # Crossover probability
P_MUTATION = 0.1                                            # Probability of mutation of an individual
MAX_GENERATIONS = 50
HALL_OF_FAME_SIZE = 1

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

toolbox = base.Toolbox()

# Create an operator that randomly returns 0 or 1
toolbox.register("zeroOrOne", random.randint, 0, 1)

# Define a strategy for one goal, maximizing fitness
creator.create("FitnessMax", base.Fitness, weights = (1.0,))

# Create an Individual class based on a list
creator.create("Individual", list, fitness = creator.FitnessMax)

# Create an operator for creating individuals
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.zeroOrOne, len(knapsack))

# Create an operator to generate a population (list of individuals)
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Fitness calculation
def knapsackValue(individual):
    return knapsack.getValue(individual), 

toolbox.register("evaluate", knapsackValue)

# Tournament selection with tournament size 3
toolbox.register("select", tools.selTournament, tournsize = 3)

# Single point crossover
toolbox.register("mate", tools.cxTwoPoint)

# Bit-flip mutation
# indpb: independent probability of flipping each attribute
toolbox.register("mutate", tools.mutFlipBit, indpb = 1.0 / len(knapsack))

def main():
    # Create the initial population (generation 0)
    population = toolbox.populationCreator(n = POPULATION_SIZE)

    # Preparing a statistics object
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max", numpy.max)
    stats.register("avg", numpy.mean)

    # Determining the object for the Hall of Fame
    hof = tools.HallOfFame(HALL_OF_FAME_SIZE)

    # Running a genetic algorithm with the addition of a hall of fame feature.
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

    # Display the best solution found
    best = hof.items[0]
    print("-- The best individual of all time = ", best)
    print("-- Best gadget of all time = ", best.fitness.values[0])

    print("-- Backpack items = ")
    knapsack.printItems(best)

    # Extracting statistics
    maxFitnessValues, meanFitnessValues = logbook.select("max", "avg")

    # Building a statistics graph
    sns.set_style("whitegrid")
    plt.plot(maxFitnessValues, color = 'red')
    plt.plot(meanFitnessValues, color = 'green')
    plt.xlabel('Generation')
    plt.ylabel('Max / Average Fitness')
    plt.title('Max and Average Fitness by Generation')
    plt.show()

if __name__ == "__main__":
    main()