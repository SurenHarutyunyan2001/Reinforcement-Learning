from deap import base, creator, tools
import random
import array
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import elitism
import queens

NUM_OF_QUEENS = 16
POPULATION_SIZE = 300
MAX_GENERATIONS = 100
HALL_OF_FAME_SIZE = 30
P_CROSSOVER = 0.9                                   # Crossover probability
P_MUTATION = 0.1                                    # Probability of mutation of an individual

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Creating an N-Queens problem
nQueens = queens.NQueensProblem(NUM_OF_QUEENS)

toolbox = base.Toolbox()

# Defining a strategy to minimize one goal
creator.create("FitnessMin", base.Fitness, weights = (-1.0,))

# Creating a class Individual, which is a list of integers
creator.create("Individual", array.array, typecode = 'i', fitness = creator.FitnessMin)

# Creating an operator to generate random shuffled indices
toolbox.register("randomOrder", random.sample, range(len(nQueens)), len(nQueens))

# Creating an individual creation operator with shuffled indices
toolbox.register("individualCreator", tools.initIterate, creator.Individual, toolbox.randomOrder)

# Creating an operator to create a population
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Fitness calculation - calculating the number of violations
def getViolationsCount(individual):
    return nQueens.getViolationsCount(individual),  

toolbox.register("evaluate", getViolationsCount)

# Genetic operators
toolbox.register("select", tools.selTournament, tournsize = 2)
toolbox.register("mate", tools.cxUniformPartialyMatched, indpb = 2.0 / len(nQueens))
toolbox.register("mutate", tools.mutShuffleIndexes, indpb = 1.0 / len(nQueens))

def main():
    # Creation of the initial population (generation 0)
    population = toolbox.populationCreator(n = POPULATION_SIZE)

    # Preparation of a statistical object
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)
    stats.register("avg", np.mean)

    # Creating a hall-of-fame object
    hof = tools.HallOfFame(HALL_OF_FAME_SIZE)

    # Genetic algorithm flow execution with added elitism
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

    # Output of information about the best solutions
    print("- Best solutions:")
    for i in range(HALL_OF_FAME_SIZE):
        print(i, ": ", hof.items[i].fitness.values[0], " -> ", hof.items[i])

    # Plotting statistics graphs
    minFitnessValues, meanFitnessValues = logbook.select("min", "avg")
    plt.figure(1)
    sns.set_style("whitegrid")
    plt.plot(minFitnessValues, color = 'red')
    plt.plot(meanFitnessValues, color = 'green')
    plt.xlabel('Generation')
    plt.ylabel('Min/Average fitness')
    plt.title('Min and Average Fitness across Generations')

    # Building a board for the best solution
    sns.set_style("whitegrid", {'axes.grid' : False})
    nQueens.plotBoard(hof.items[0])

    # Display both graphs
    plt.show()

if __name__ == "__main__":
    main()