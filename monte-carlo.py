import numpy as np
import matplotlib.pyplot as plt

# Classe base
class MonteCarlo:
    def __init__(self, f, a, b, n):
        self.f = f # função escolhida pelo usuário
        self.a = a # limite inferior
        self.b = b # limite superior
        self.n = n # número de pontos aleatórios

        # gera pontos aleatórios no intervalo [a,b]
        self.xrand = np.random.uniform(a, b, n)

    def func(self, x):
        return self.f(x)

    def step(self):
        raise NotImplementedError


# Classe de integração para 1 variável

class IntegrationSingleVariable(MonteCarlo):
    def __init__(self, f, a, b, n):
        super().__init__(f, a, b, n)

    def step(self):
        # estimativa de Monte Carlo
        valores = self.func(self.xrand)
        altura_media = np.mean(valores)
        return (self.b - self.a) * altura_media

    def simulate_and_plot(self, num_simulations=200):
        areas = []

        for _ in range(num_simulations):
            self.xrand = np.random.uniform(self.a, self.b, self.n)
            areas.append(self.step())

        areas = np.array(areas)

        # resultados
        media = np.mean(areas)
        erro = np.std(areas)

        print(f"Resultado da integral: {media:.6f}")
        print(f"Desvio padrão: ± {erro:.6f}")

        return media, erro
