import numpy as np

class Rotation:
    def __init__(self, theta_deg, sigma):
        self.theta = np.radians(theta_deg)
        self.sigma = np.array(sigma, dtype=float)

    def Rx(self):
        tx = self.theta[0]
        return np.array([
            [1, 0, 0],
            [0, np.cos(tx), -np.sin(tx)],
            [0, np.sin(tx),  np.cos(tx)]
        ])

    def Ry(self):
        ty = self.theta[1]
        return np.array([
            [ np.cos(ty), 0, np.sin(ty)],
            [ 0,          1, 0         ],
            [-np.sin(ty), 0, np.cos(ty)]
        ])

    def Rz(self):
        tz = self.theta[2]
        return np.array([
            [np.cos(tz), -np.sin(tz), 0],
            [np.sin(tz),  np.cos(tz), 0],
            [0, 0, 1]
        ])

    def rotate(self):
        R = self.Rz() @ self.Ry() @ self.Rx()
        return R @ self.sigma


# SUBCLASSE: QUATERNION ROTATION codificam informações sobre uma rotação do ângulo do eixo em torno de um eixo arbitrário.

class QuaternionRotation(Rotation):

    @staticmethod
    def normalize(q):
        return q / np.linalg.norm(q)

    @staticmethod
    def euler_to_quaternion(theta):
        tx, ty, tz = theta / 2
        cx, sx = np.cos(tx), np.sin(tx)
        cy, sy = np.cos(ty), np.sin(ty)
        cz, sz = np.cos(tz), np.sin(tz)

        # Ordem XYZ
        w = cx * cy * cz + sx * sy * sz
        x = sx * cy * cz - cx * sy * sz
        y = cx * sy * cz + sx * cy * sz
        z = cx * cy * sz - sx * sy * cz
        
        return np.array([w, x, y, z], dtype=float)

    @staticmethod
    def quaternion_multiply(q1, q2): # implementa Produto de Hamilton (multiplicação de quatérnios não é comutativa)
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2

        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ])

    def rotate(self):
        # Converte ângulos para quaternion
        q = self.normalize(self.euler_to_quaternion(self.theta))

        w, x, y, z = q
        v = np.array([0, *self.sigma])  # vetor como quaternion puro
        qc = np.array([w, -x, -y, -z])  # conjugado

        v_rot = self.quaternion_multiply(
            self.quaternion_multiply(q, v),
            qc
        )

        # retorna a parte vetorial
        return v_rot[1:]
