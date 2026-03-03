from deap import base, algorithms, creator, tools
import algelitism
import random
import matplotlib.pyplot as plt
import numpy as np
import gym

env = gym.make('MountainCar-v0')

LENGTH_CHROM = 200                                                      # Length of the chromosome to be optimized
POPULATION_SIZE = 50                                                    # Number of individuals in a population
P_CROSSOVER = 0.9                                                       # Probability of crossing
P_MUTATION = 0.2                                                        # Probability of mutation of an individual
MAX_GENERATIONS = 150                                                   # Maximum number of generations
HALL_OF_FAME_SIZE = 3

hof = tools.HallOfFame(HALL_OF_FAME_SIZE)

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

creator.create("FitnessMin", base.Fitness, weights = (-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("randomAction", random.randint, 0, 2)
toolbox.register("individualCreator", tools.initRepeat, creator.Individual, toolbox.randomAction, LENGTH_CHROM)
toolbox.register("populationCreator", tools.initRepeat, list, toolbox.individualCreator)

population = toolbox.populationCreator(n=POPULATION_SIZE)

def getCarScore(individual):
    FLAG_LOCATION = 0.5
    observation = env.reset()
    actionCounter = 0

    for action in individual:
        actionCounter += 1
        result = env.step(action)
        observation = result[0]
        reward = result[1]
        done = result[2]  

        if done:
            break

    if actionCounter < LENGTH_CHROM:
        score = 0 - (LENGTH_CHROM - actionCounter) / LENGTH_CHROM
    else:
        score = abs(observation[0] - FLAG_LOCATION)

    return score,

toolbox.register("evaluate", getCarScore)
toolbox.register("select", tools.selTournament, tournsize = 2)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", tools.mutUniformInt, low = 0, up = 2, indpb = 1.0 / LENGTH_CHROM)

stats = tools.Statistics(lambda ind: ind.fitness.values)
stats.register("min", np.min)
stats.register("avg", np.mean)

#algelitism.eaSimpleElitism
#algorithms.eaSimple
population, logbook = algelitism.eaSimpleElitism(
    population, 
    toolbox,
    cxpb = P_CROSSOVER,
    mutpb = P_MUTATION,
    ngen = MAX_GENERATIONS,
    halloffame = hof,
    stats = stats,
    verbose = True
)

maxFitnessValues, meanFitnessValues = logbook.select("min", "avg")

best = hof.items[0]
print(best)

plt.plot(maxFitnessValues, color = 'red')
plt.plot(meanFitnessValues, color = 'green')
plt.xlabel('Generation')
plt.ylabel('Max/average fitness')
plt.title('Dependence of maximum and average fitness on generation')
plt.show()

observation = env.reset()

for action in best:
    env.step(action)
    env.render()
env.close()