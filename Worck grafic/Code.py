# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported:
# pip install numpy==1.21.0

import numpy as np
from deap import base, creator, tools
import random
import matplotlib.pyplot as plt
import seaborn as sns
import elitism
import nurses

HARD_CONSTRAINT_PENALTY = 10                # Penalty coefficient for violation of strict restrictions
POPULATION_SIZE = 300
P_CROSSOVER = 0.9                           # Crossover probability
P_MUTATION = 0.1                            # Probability of mutation of an individual
MAX_GENERATIONS = 200
HALL_OF_FAME_SIZE = 30

# Setting the initial value of the random seed
RANDOM_SEED = 42
random.seed(RANDOM_SEED)

toolbox = base.Toolbox()

# Create an instance of the nurse scheduling task
nsp = nurses.NurseSchedulingProblem(HARD_CONSTRAINT_PENALTY)

# Single goal by maximizing fitness
creator.create("FitnessMin", base.Fitness, weights = (-1.0,))

# Create an Individual class based on a list
creator.create("Individual", list, fitness = creator.FitnessMin)

# Create an operator that randomly returns 0 or 1
toolbox.register("zeroOrOne", random.randint, 0, 1)

# Create an operator to populate the Individual instance
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.zeroOrOne, len(nsp))

# Create an operator for the population to generate a list of individuals
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Function for calculating fitness
def getCost(individual):
    return nsp.getCost(individual),  

toolbox.register("evaluate", getCost)

# Genetic operators
toolbox.register("select", tools.selTournament, tournsize = 2)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutFlipBit, indpb = 1.0 / len(nsp))


def main():
    # Create the initial population (generation 0)
    population = toolbox.populationCreator(n = POPULATION_SIZE)

    # Preparing a statistics object
    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("min", np.min)
    stats.register("avg", np.mean)

    # Defining a hall-of-fame object
    hof = tools.HallOfFame(HALL_OF_FAME_SIZE)

    # Implementing a genetic algorithm with an added hall-of-fame feature.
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

    # Print the best solution found
    best = hof.items[0]
    print("-- Best individual = ", best)
    print("-- Best fitnessь = ", best.fitness.values[0])
    print("-- Schedule = ")
    nsp.printScheduleInfo(best)

    # Extracting statistics
    minFitnessValues, meanFitnessValues = logbook.select("min", "avg")

    sns.set_style("whitegrid")
    plt.plot(minFitnessValues, color = 'red')
    plt.plot(meanFitnessValues, color = 'green')
    plt.xlabel('Generation')
    plt.ylabel('Min/Average Fitness')
    plt.title('Min and Average Fitness across Generations')
    plt.show()

if __name__ == "__main__":
    main()