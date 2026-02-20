import operator
import math
import random
import numpy as np
from deap import algorithms, base, creator, tools, gp

# Оператор ділення з обробкою ділення на нуль
def division_operator(numerator, denominator):
    if denominator == 0:
        return 1
    return numerator / denominator

# Функція оцінювання для генетичного програмування
def eval_func(individual, points):
    # Перетворення деревовидного виразу в callable функцію
    func = toolbox.compile(expr=individual)
    # Обчислення середньої квадратичної помилки (MSE)
    mse = ((func(x) - (2 * x**3 - 3 * x**2 + 4 * x - 1))**2 for x in points)
    return math.fsum(mse) / len(points),

# Функція для створення панелі інструментів
def create_toolbox():
    # Створення набору примітивів
    pset = gp.PrimitiveSet("MAIN", 1)
    pset.addPrimitive(operator.add, 2)
    pset.addPrimitive(operator.sub, 2)
    pset.addPrimitive(operator.mul, 2)
    pset.addPrimitive(division_operator, 2)  # Поділ з обробкою нуля
    pset.addPrimitive(operator.neg, 1)       # Унарний мінус
    pset.addPrimitive(math.cos, 1)           # Функція косинусу
    pset.addPrimitive(math.sin, 1)           # Функція синусу

    # Ефемерна константа
    pset.addEphemeralConstant("rand101", lambda: random.randint(-1, 1))
    # Перейменування аргументів
    pset.renameArguments(ARG0='x')

    # Створення об'єктів fitness та individual
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

    # Ініціалізація панелі інструментів
    toolbox = base.Toolbox()
    # Реєстрація функцій та структур
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=2)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)
    toolbox.register("evaluate", eval_func, points=[x / 10. for x in range(-10, 10)])
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    # Декорація для обмеження висоти дерев
    toolbox.decorate("mate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))
    toolbox.decorate("mutate", gp.staticLimit(key=operator.attrgetter("height"), max_value=17))

    return toolbox


if __name__ == "__main__":
    # Встановлення генератора випадкових чисел
    random.seed(7)

    # Створення панелі інструментів
    toolbox = create_toolbox()

    # Створення популяції та Hall of Fame
    population = toolbox.population(n=450)
    hall_of_fame = tools.HallOfFame(1)

    # Статистика та MultiStatistics для обробки статистичних даних
    stats_fit = tools.Statistics(lambda x: x.fitness.values)
    stats_size = tools.Statistics(len)

    # Реєстрація статистики
    mstats = tools.MultiStatistics(fitness=stats_fit, size=stats_size)
    mstats.register("avg", np.mean)
    mstats.register("std", np.std)
    mstats.register("min", np.min)
    mstats.register("max", np.max)

    # Параметри еволюції
    probab_crossover = 0.4
    probab_mutate = 0.2
    num_generations = 60

    # Запуск еволюційного алгоритму з параметрами
    population, log = algorithms.eaSimple(
        population,
        toolbox,
        probab_crossover,
        probab_mutate,
        num_generations,
        stats=mstats,
        halloffame=hall_of_fame,
        verbose=True
    )
