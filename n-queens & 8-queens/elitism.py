# Install an older version of numpy (e.g. 1.21.0) where np.bool8 is supported
# pip install numpy==1.21.0

from deap import tools, algorithms

def eaSimpleWithElitism(population, toolbox, cxpb, mutpb, ngen, stats = None, halloffame = None, verbose = __debug__):
    # This algorithm is similar to the DEAP eaSimple() algorithm, with the modification that
    # the mechanism of elitism with halloffame is used. Individuals contained in halloffame,
    # are directly introduced into the next generation and are not subject to genetic operators
    # choice, crossover and mutation.
    
    logbook = tools.Logbook()                                                               # Creating a log file
    logbook.header = ['gen', 'nevals'] + (stats.fields if stats else [])                    # Headline for a magazine

    # Evaluation of individuals with invalid fitness
    invalid_ind = [ind for ind in population if not ind.fitness.valid]                      # List of invalid individuals
    fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)                                  # Fitness assessment
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit                                                            # Assigning fitness values

    if halloffame is None:
        raise ValueError("The halloffame parameter must not be empty !")                    # Testing for halloffame

    halloffame.update(population)                                                           # Updating halloffame to reflect the current population
    hof_size = len(halloffame.items) if halloffame.items else 0                             # Halloffame size

    record = stats.compile(population) if stats else {}                                     # Collecting statistics for the population
    logbook.record(gen = 0, nevals = len(invalid_ind), **record)                            # Logging statistics
    if verbose:
        print(logbook.stream)                                                               # Output information if verbose is enabled

    # The beginning of the generational process
    for gen in range(1, ngen + 1):
        # Selecting individuals for the next generation
        offspring = toolbox.select(population, len(population) - hof_size)                  # Selection of offspring

        # Variation of the pool of individuals (crossover and mutation)
        offspring = algorithms.varAnd(offspring, toolbox, cxpb, mutpb)                      # Application of genetic operators

        # Evaluation of individuals with invalid fitness
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]                   # List of invalid individuals
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)                              # Fitness assessment
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit                                                        # Assigning fitness values

        # Adding the best individuals back into the population
        offspring.extend(halloffame.items)                                                  # Adding Elite Individuals

        # Halloffame updated to include new characters
        halloffame.update(offspring)

        # Replacing the current population with descendants
        population[:] = offspring

        # Logging current generation statistics
        record = stats.compile(population) if stats else {}
        logbook.record(gen = gen, nevals = len(invalid_ind), **record)                      # Journal entry
        if verbose:
            print(logbook.stream)                                                           # Output information if verbose is enabled

    return population, logbook                                                              # Return the population and log