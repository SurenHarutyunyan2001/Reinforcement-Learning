from deap import tools
from deap.algorithms import varAnd

def eaSimpleElitism(population, toolbox, cxpb, mutpb, ngen, stats = None, halloffame = None, verbose = __debug__, callback = None):
    # Rewritten eaSimple algorithm with an element of elitism
    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])

    # Evaluation of individuals with invalid fitness
    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit

    if halloffame is not None:
        halloffame.update(population)

    hof_size = len(halloffame.items) if halloffame.items else 0

    record = stats.compile(population) if stats else {}
    logbook.record(gen = 0, nevals = len(invalid_ind), **record)
    if verbose:
        print(logbook.stream)

    # The beginning of the generational process
    for gen in range(1, ngen + 1):
        # Selecting individuals for the next generation
        offspring = toolbox.select(population, len(population) - hof_size)

        # Mutation and crossbreeding to create a new generation
        offspring = varAnd(offspring, toolbox, cxpb, mutpb)

        # Evaluation of individuals with invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        offspring.extend(halloffame.items)

        # Hall of Fame update with new individuals
        if halloffame is not None:
            halloffame.update(offspring)

        # Replacing the current population with descendants
        population[:] = offspring

        # Adding current generation statistics to the log
        record = stats.compile(population) if stats else {}
        logbook.record(gen = gen, nevals = len(invalid_ind), **record)
        if verbose:
            print(logbook.stream)

        if callback:
            callback[0](*callback[1])

    return population, logbook