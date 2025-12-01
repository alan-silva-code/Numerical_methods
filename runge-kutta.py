import numpy as np

class RungeKutta:
    def __init__(self, f, t0, y0, dt):
        self.f = f
        self.t = t0
        self.y = y0
        self.dt = dt

    def step(self):
        raise NotImplementedError
        

class RungeKutta4(RungeKutta):
    def __init__(self, f, t0, y0, dt):
        # Chama o construtor da classe mãe
        super().__init__(f, t0, y0, dt)

    def step(self):
        dt = self.dt
        t = self.t
        y = self.y
        f = self.f

        k1 = f(t, y)
        k2 = f(t + 0.5*dt, y + 0.5*dt*k1)
        k3 = f(t + 0.5*dt, y + 0.5*dt*k2)
        k4 = f(t + dt, y + dt*k3)

        self.y = y + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
        self.t = t + dt
        return self.t, self.y
