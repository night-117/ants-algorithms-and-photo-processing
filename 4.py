import numpy as np
import matplotlib.pyplot as plt

# Карта відстаней з феромонами
class CityMap:
    def __init__(self, distances_matrix, cities_count):
        self.distances = distances_matrix
        self.numberOfCities = cities_count
        # Феромони рандомно ініціалізуються
        self.pheromones = [[np.random.rand() for j in range(cities_count)] for i in range(cities_count)]

    # Оновлення значення феромонів
    def upd_pheromones(self, evaporation_rate, pheromone_delta):
        for i, row in enumerate(self.pheromones):
            for j, col in enumerate(row):
                self.pheromones[i][j] *= (1 - evaporation_rate)
                self.pheromones[i][j] += pheromone_delta[i][j]


# Клас, що описує мураху та її дії
class Ant:
    def __init__(self, city_start):
        self.startingCity = city_start
        self.currentCity = city_start
        self.distance = 0
        self.visitedCities = [city_start]

    # Переміщення мурахи в нове місто
    def move(self, city_new, distance):
        self.currentCity = city_new
        self.visitedCities.append(city_new)
        self.distance += distance


# Клас, що описує колонію мурах
class Colony:
    maxColonyCycles = 50
    pheromoneAddition = 0.0005
    pheromoneEvaporationRate = 0.2
    pheromoneImportance = 0.01
    distanceImportance = 9.5
    antCanVisitPreviousCities = False

    def __init__(self, ants_num):
        self.numberOfAnts = ants_num

    # Пошук найкоротшого шляху
    def find_route(self, city_map, city_num):
        min_dist = float('inf')
        route = []

        for cycle in range(self.maxColonyCycles):
            pheromones_delta = [[0.0 for i in range(city_map.numberOfCities)] for j in range(city_map.numberOfCities)]

            for antNumber in range(self.numberOfAnts):
                ant = Ant(city_num)

                # Поки мураха не відвідає всі міста
                while len(ant.visitedCities) < city_map.numberOfCities:
                    next_city = self.get_next_city(ant, city_map)
                    ant.move(next_city, city_map.distances[ant.currentCity][next_city])

                # Повернення до стартового міста
                ant_dist = ant.distance + city_map.distances[ant.currentCity][ant.startingCity]

                if ant_dist < min_dist:
                    min_dist = ant_dist
                    route = ant.visitedCities

                # Оновлення феромонів на основі маршруту
                for city in range(len(ant.visitedCities) - 1):
                    pheromones_delta[ant.visitedCities[city]][ant.visitedCities[city + 1]] += self.pheromoneAddition / ant_dist

            # Оновлення феромонів з урахуванням випаровування
            city_map.upd_pheromones(self.pheromoneEvaporationRate, pheromones_delta)

        return min_dist, route

    # Формування списку ймовірностей переміщення мурахи в місто
    def get_probabilities(self, ant, city_map):
        result = [0 for i in range(city_map.numberOfCities)]
        total_probability = 0

        for newCity in range(city_map.numberOfCities):
            if (newCity != ant.currentCity) and (self.antCanVisitPreviousCities or newCity not in ant.visitedCities):
                probability = pow(city_map.pheromones[ant.currentCity][newCity], self.pheromoneImportance) * \
                              pow(1 / city_map.distances[ant.currentCity][newCity], self.distanceImportance)
                result[newCity] = probability
                total_probability += probability

        result = [result[i] / total_probability for i in range(city_map.numberOfCities)]
        return result

    # Вибір наступного міста для мурахи
    def get_next_city(self, ant, city_map):
        probabilities = self.get_probabilities(ant, city_map)
        random_value = np.random.rand()

        for i in range(city_map.numberOfCities):
            if probabilities[i] > random_value:
                return i
            else:
                random_value -= probabilities[i]

        # Якщо мураха не знайшла місто за ймовірностями
        return -1


# Відстані між містами (скорочено для прикладу, у тебе вже є повна матриця)
distance = [
    [0, 645, 868],
    [645, 0, 252],
    [868, 252, 0]
]

# Список міст
cities = ['Вінниця', 'Дніпро', 'Донецьк']

# Основна функція програми
if __name__ == '__main__':
    # Пошук відповіді задачі
    cityMap = CityMap(distance, len(distance[0]))
    colony = Colony(len(distance[0]))

    # Полтава визначена як стартове місто (замінено на Вінницю для прикладу)
    start_city_index = cities.index('Вінниця')
    result = colony.find_route(cityMap, start_city_index)

    print(f"Отриманий найкоротший шлях: {result[0]} км")

    # Вивід отриманого маршруту
    cityRoutes = "Отриманий маршрут: "
    for i in result[1]:
        cityRoutes += cities[i]
        if i != result[1][-1]:
            cityRoutes += "->"
    print(cityRoutes)

    # Графічне відображення отриманих даних
    fig = plt.figure(figsize=(8, 8))
    plt.xticks([i + 1 for i in range(len(cities))])
    plt.yticks([i for i in range(len(cities))], cities)
    plt.xlabel("Номери міст")
    plt.ylabel("Назви міст")
    plt.title("Маршрут пройдений комівояжером")
    plt.plot(result[1], range(len(result[1])), ms=12, marker='*', mfc='r',
             mec='black', mew=2, color='black', ls="--")
    plt.grid()
    plt.show()
