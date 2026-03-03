# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

from deap import tools, algorithms

def eaSimpleWithElitism(
        population, 
        toolbox, 
        cxpb, 
        mutpb, 
        ngen, 
        stats = None,
        halloffame = None, 
        verbose = __debug__
        ):
    
    """
    This algorithm is similar to the DEAP eaSimple() algorithm, with the 
    modification that it uses halloffame to implement the elitism mechanism. 
    Individuals contained in halloffame are directly included in the next 
    generation and are not subject to genetic selection, crossover, or mutation.
    """
    logbook = tools.Logbook()
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])

    # Evaluation of individuals with invalid fitness
    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit

    if halloffame is None:
        raise ValueError("The halloffame parameter must not be empty !")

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

        # Mutation and crossover in a group of individuals
        offspring = algorithms.varAnd(offspring, toolbox, cxpb, mutpb)

        # Evaluation of individuals with invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        # Adding the best back to the population
        offspring.extend(halloffame.items)

        # Halloffame update with generated individuals
        halloffame.update(offspring)

        # Replacing the current population with descendants
        population[:] = offspring

        # Adding current generation statistics to the log
        record = stats.compile(population) if stats else {}
        logbook.record(gen = gen, nevals = len(invalid_ind), **record)
        if verbose:
            print(logbook.stream)

    return population, logbook