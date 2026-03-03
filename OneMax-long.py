import random
import matplotlib.pyplot as plt
import seaborn as sns
from deap import base, creator, tools

ONE_MAX_LENGTH = 100            # Length of the bit string to be optimized
POPULATION_SIZE = 200           # Population size
P_CROSSOVER = 0.9               # Probability of crossing
P_MUTATION = 0.1                # Mutation probability
MAX_GENERATIONS = 50            # Maximum number of generations

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# Creating a "toolkit" for a genetic algorithm
toolbox = base.Toolbox()

# Operator that randomly returns 0 or 1
toolbox.register("zeroOrOne", random.randint, 0, 1)

# Determining the strategy for maximizing the fitness function
creator.create("FitnessMax", base.Fitness, weights = (1.0,))

# Creating an Individual class from a list
creator.create("Individual", list, fitness = creator.FitnessMax)

# Operator for creating individuals
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.zeroOrOne, ONE_MAX_LENGTH)

# Operator for creating a population
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

# Fitness calculation function
# Returns the number of ones in a bit string
def oneMaxFitness(individual):
    return sum(individual), 

toolbox.register("evaluate", oneMaxFitness)

# Tournament selection with tournament size 3
toolbox.register("select", tools.selTournament, tournsize = 3)

# One-point cross
toolbox.register("mate", tools.cxOnePoint)

# Mutation: Bit flip with probability 1/ONE_MAX_LENGTH
toolbox.register("mutate", tools.mutFlipBit, indpb = 1.0 / ONE_MAX_LENGTH)

def main():
    # Creating an initial population
    population = toolbox.populationCreator(n = POPULATION_SIZE)
    generationCounter = 0

    # Calculate the fitness for each individual in the population
    fitnessValues = list(map(toolbox.evaluate, population))
    for individual, fitnessValue in zip(population, fitnessValues):
        individual.fitness.values = fitnessValue

    # Extracting fitness values ​​from a population
    fitnessValues = [individual.fitness.values[0] for individual in population]

    # Initializing lists for storing statistics
    maxFitnessValues = []
    meanFitnessValues = []

    # The main evolutionary cycle
    while max(fitnessValues) < ONE_MAX_LENGTH and generationCounter < MAX_GENERATIONS:
        generationCounter += 1

        # Selection of individuals for the next generation
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        # Apply the crossover operator
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < P_CROSSOVER:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        # Apply the mutation operator
        for mutant in offspring:
            if random.random() < P_MUTATION:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # Calculating fitness for new individuals
        freshIndividuals = [ind for ind in offspring if not ind.fitness.valid]
        freshFitnessValues = list(map(toolbox.evaluate, freshIndividuals))
        for individual, fitnessValue in zip(freshIndividuals, freshFitnessValues):
            individual.fitness.values = fitnessValue

        # Replacing the current population with a new generation
        population[:] = offspring

        # Statistics update
        fitnessValues = [ind.fitness.values[0] for ind in population]
        maxFitness = max(fitnessValues)
        meanFitness = sum(fitnessValues) / len(population)
        maxFitnessValues.append(maxFitness)
        meanFitnessValues.append(meanFitness)
        print(f"- Generation {generationCounter}: Max. fitness = {maxFitness}, Average fitness = {meanFitness}")

        # The best individual is derived
        best_index = fitnessValues.index(max(fitnessValues))
        print("Best individual =", *population[best_index], "\n")

    # Plotting the evolution graph
    sns.set_style("whitegrid")
    plt.plot(maxFitnessValues, color = 'red', label = 'Max. fitness')
    plt.plot(meanFitnessValues, color = 'green', label = 'Average fitnessь')
    plt.xlabel('Generation')
    plt.ylabel('Adaptabilityь')
    plt.title('Evolution of fitness')
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()