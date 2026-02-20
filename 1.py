import random
from deap import base, creator, tools

# Функція оцінювання
def eval_func(individual):
    target_sum = 45
    return len(individual) - abs(sum(individual) - target_sum),

# Функція для створення інструментарію
def create_toolbox(num_bits):
    # Створення класу FitnessMax із вагами для максимізації
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    # Створення класу Individual для окремого індивідуума
    creator.create("Individual", list, fitness=creator.FitnessMax)
    # Ініціалізація інструментарію
    toolbox = base.Toolbox()
    # Реєстрація генератора випадкових атрибутів
    toolbox.register("attr_bool", random.randint, 0, 1)
    # Ініціалізація структури індивідуума
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_bool, num_bits)
    # Визначення популяції як список індивідуумів
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    # Реєстрація функції оцінювання
    toolbox.register("evaluate", eval_func)
    # Реєстрація оператора кросинговеру
    toolbox.register("mate", tools.cxTwoPoint)
    # Реєстрація оператора мутації
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    # Реєстрація оператора відбору
    toolbox.register("select", tools.selTournament, tournsize=3)
    return toolbox


if __name__ == "__main__":
    num_bits = 75
    toolbox = create_toolbox(num_bits)
    random.seed(7)

    population = toolbox.population(n=500)
    probab_crossing, probab_mutating = 0.5, 0.2
    num_generations = 60

    print('\nПочаток процесу еволюції')

    # Оцінка початкової популяції
    fitnesses = list(map(toolbox.evaluate, population))
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit
    print('\nОцінено', len(population), 'індивідуумів')

    # Ітерація через покоління
    for g in range(num_generations):
        print("\n===== Покоління", g)

        # Вибір наступних індивідуумів
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        # Кросинговер
        for child1, child2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < probab_crossing:
                toolbox.mate(child1, child2)
                del child1.fitness.values
                del child2.fitness.values

        # Мутація
        for mutant in offspring:
            if random.random() < probab_mutating:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # Оцінка індивідуумів із недійсними значеннями
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit
        print('Оцінено', len(invalid_ind), 'індивідуумів')

        # Заміна популяції потомством
        population[:] = offspring

        # Збір і друк статистики
        fits = [ind.fitness.values[0] for ind in population]
        length = len(population)
        mean = sum(fits) / length
        std = (sum((x - mean) ** 2 for x in fits) / length) ** 0.5
        print('Min =', min(fits), ', Max =', max(fits))
        print('Середнє значення =', round(mean, 2), ', Стандартне відхилення =',
              round(std, 2))

    print("\n==== Кінець еволюції")
    best_ind = tools.selBest(population, 1)[0]
    print('\nНайкращий індивідуум:\n', best_ind)
    print('\nКількість одиниць:', sum(best_ind))
