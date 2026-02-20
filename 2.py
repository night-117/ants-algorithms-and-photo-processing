import numpy as np
import matplotlib.pyplot as plt
from deap import algorithms, base, benchmarks, cma, creator, tools

# Функція створення інструментарію з відповідними параметрами
def create_toolbox(strategy):
    # Створення класу FitnessMin для мінімізації
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    # Створення класу Individual, що буде використовуватися для представлення індивідуумів
    creator.create("Individual", list, fitness=creator.FitnessMin)
    # Ініціалізація інструментарію
    toolbox = base.Toolbox()
    # Реєстрація функції оцінювання
    toolbox.register("evaluate", benchmarks.rastrigin)
    # Ініціалізація генератора випадкових чисел для відтворюваності
    np.random.seed(7)
    # Реєстрація методів generate та update
    toolbox.register("generate", strategy.generate, creator.Individual)
    toolbox.register("update", strategy.update)
    return toolbox


# Основна функція для процесу еволюції
if __name__ == "__main__":
    # Визначення кількості індивідуумів та кількості поколінь
    num_individuals = 10
    num_generations = 125

    # Створення стратегії за допомогою CMA-ES
    strategy = cma.Strategy(
        centroid=[5.0] * num_individuals,
        sigma=5.0,
        lambda_=20 * num_individuals
    )

    # Створення інструментарію на основі стратегії
    toolbox = create_toolbox(strategy)

    # Створення Hall of Fame для відстеження найкращих індивідуумів
    hall_of_fame = tools.HallOfFame(1)

    # Реєстрація статистики
    stats = tools.Statistics(lambda x: x.fitness.values)
    stats.register("avg", np.mean)
    stats.register("std", np.std)
    stats.register("min", np.min)
    stats.register("max", np.max)

    # Визначення логбуку для зберігання даних еволюції
    logbook = tools.Logbook()
    logbook.header = "gen", "evals", "std", "min", "avg", "max"

    # Визначення масивів для зберігання даних
    sigma = np.ndarray((num_generations, 1))
    axis_ratio = np.ndarray((num_generations, 1))
    diagD = np.ndarray((num_generations, num_individuals))
    fbest = np.ndarray((num_generations, 1))
    best = np.ndarray((num_generations, num_individuals))
    std = np.ndarray((num_generations, num_individuals))

    # Ітерація через покоління
    for gen in range(num_generations):
        # Генерація нової популяції
        population = toolbox.generate()

        # Оцінка індивідуумів
        fitnesses = toolbox.map(toolbox.evaluate, population)
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit

        # Оновлення стратегії
        toolbox.update(population)

        # Оновлення Hall of Fame та статистики
        hall_of_fame.update(population)
        record = stats.compile(population)
        logbook.record(evals=len(population), gen=gen, **record)

        # Збереження даних для побудови графіків
        sigma[gen] = strategy.sigma
        axis_ratio[gen] = max(strategy.diagD) ** 2 / min(strategy.diagD) ** 2
        diagD[gen, :num_individuals] = strategy.diagD ** 2
        fbest[gen] = hall_of_fame[0].fitness.values
        best[gen, :num_individuals] = hall_of_fame[0]
        std[gen, :num_individuals] = np.std(population, axis=0)

    # Візуалізація результатів
    x = list(range(0, strategy.lambda_ * num_generations, strategy.lambda_))

    # Побудова статистичних графіків
    avg, max_, min_ = logbook.select("avg", "max", "min")

    # Графік зміни середньої, мінімальної та максимальної пристосованості
    plt.figure()
    plt.semilogy(x, avg, "--b", label="Середня")
    plt.semilogy(x, max_, "--b", label="Максимальна")
    plt.semilogy(x, min_, "-b", label="Мінімальна")
    plt.semilogy(x, fbest, "-c", label="Найкращий індивідуум")
    plt.semilogy(x, sigma, "-g", label="Sigma")
    plt.semilogy(x, axis_ratio, "-r", label="Axis Ratio")
    plt.grid(True)
    plt.title("Синій: значення f, зелений: sigma, червоний: axis ratio")
    plt.legend()

    # Графік зміни найкращих індивідуумів
    plt.figure()
    plt.plot(x, best)
    plt.grid(True)
    plt.title("Найкращі індивідууми")

    # Графік масштабування
    plt.figure()
    plt.semilogy(x, diagD)
    plt.grid(True)
    plt.title("Масштабування (всі основні осі)")

    # Графік стандартних відхилень
    plt.figure()
    plt.semilogy(x, std)
    plt.grid(True)
    plt.title("Стандартне відхилення по всіх координатах")

    # Показати всі графіки
    plt.show()
