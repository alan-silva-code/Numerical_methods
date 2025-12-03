import numpy as np

# ==============================================================================
# Módulo de Rotações 3D
# ==============================================================================
# Contém:
# 1. safe_rotation_matrix: Utilitário para corrigir erros numéricos em matrizes.
# 2. RotationBase: Classe abstrata com sistema de cache.
# 3. Rotation: Implementação via Ângulos de Euler.
# 4. QuaternionRotation: Implementação via Quatérnios.
# ==============================================================================

def safe_rotation_matrix(R):
    #https://www.cs.cmu.edu/~venkatg/teaching/CStheory-infoage/book-chapter-4.pdf
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError("safe_rotation_matrix: R deve ser 3x3")

    # Decomposição SVD: R = U @ S @ Vt
    # S contém as escalas (deformações)
    U, _, Vt = np.linalg.svd(R)
    R_corr = U @ Vt

    # Verifica se houve reflexão (determinante negativo = espelhamento).
    # Se sim, inverte a última coluna de U para corrigir.
    if np.linalg.det(R_corr) < 0:
        U[:, -1] *= -1
        R_corr = U @ Vt

    return R_corr


class RotationBase:
    # Classe base para todas as representações de rotação."

    def __init__(self):
        # Cache armazena a matriz calculada
        self._R_cache = None

    def invalidate_cache(self):
        # Marca o cache como sujo
        self._R_cache = None

    def as_matrix(self, safe=True):
        """
        Deve ser implementado pelas subclasses.
        """
        raise NotImplementedError

    def rotate_point(self, p, safe=True):
        """
        Aplica a rotação a um único ponto 3D.
        """
        p = np.asarray(p, dtype=float)
        R = self.as_matrix(safe=safe)
        return R @ p

    def rotate_points(self, P, safe=True):
        """
        Aplica a rotação a múltiplos pontos
        """
        P = np.asarray(P, dtype=float)
        R = self.as_matrix(safe=safe)
        # Transpõe para multiplicar (3,3) @ (3, N) e depois destranspõe
        return (R @ P.T).T


class Rotation(RotationBase):
    """
    Representa rotações usando Ângulos de Euler (X, Y, Z).
    https://mathworld.wolfram.com/RotationMatrix.html
    https://mathworld.wolfram.com/EulerAngles.html
    """

    def __init__(self, theta_deg, vector=None):
        """
            theta_deg: Lista [x, y, z] com ângulos em graus.
            vector: (Opcional) Vetor inicial para armazenar junto com a rotação.
        """
        super().__init__()
        self.set_angles_deg(theta_deg)
        self.vector = np.array(vector, dtype=float) if vector is not None else None

    def set_angles_deg(self, theta_deg):
        """Define novos ângulos e invalida o cache antigo."""
        theta = np.asarray(theta_deg, dtype=float)
        if theta.shape != (3,):
            raise ValueError("Theta deve ter 3 ângulos (graus).")
        self.theta = np.radians(theta) 
        self.invalidate_cache()

    def _Rx(self):
        c, s = np.cos(self.theta[0]), np.sin(self.theta[0])
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def _Ry(self):
        c, s = np.cos(self.theta[1]), np.sin(self.theta[1])
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def _Rz(self):
        c, s = np.cos(self.theta[2]), np.sin(self.theta[2])
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def as_matrix(self, safe=True):
        # Se já calculamos antes e nada mudou, retorna o valor da memória (rápido)
        if self._R_cache is not None:
            return safe_rotation_matrix(self._R_cache) if safe else self._R_cache

        # Calcula R = Rz * Ry * Rx
        R = self._Rz() @ (self._Ry() @ self._Rx())
        
        self._R_cache = R # Salva no cache
        return safe_rotation_matrix(R) if safe else R


class QuaternionRotation(RotationBase):
    """
    https://danceswithcode.net/engineeringnotes/quaternions/quaternions.html
    Representa rotações usando Quatérnios (w, x, y, z).
    """

    def __init__(self, q=None):
        super().__init__()
        # Inicializa como identidade (sem rotação) 
        self.q = np.array([1.0, 0.0, 0.0, 0.0]) if q is None else np.asarray(q, dtype=float)
        self.normalize() # Garante que é um quatérnio unitário

    def normalize(self):
        """Normaliza o quatérnio para norma 1 ."""
        norm = np.linalg.norm(self.q)
        if norm < 1e-12:
            # Evita divisão por zero resetando para identidade
            self.q = np.array([1.0, 0.0, 0.0, 0.0]) 
        else:
            self.q /= norm
        self.invalidate_cache()

    # --- Construtores Alternativos (Factory Methods) ---
    
    @classmethod
    def from_axis_angle(cls, axis, angle_rad):
        """Cria rotação a partir de um eixo arbitrário e um ângulo (radianos)."""
        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis) # Normaliza eixo
        
        # Fórmula do meio-ângulo: q = [cos(a/2), sin(a/2)*x, sin(a/2)*y, sin(a/2)*z]
        s = np.sin(angle_rad / 2.0)
        w = np.cos(angle_rad / 2.0)
        x, y, z = axis * s
        return cls([w, x, y, z])

    @classmethod
    def from_euler(cls, angles_deg):
        """Converte ângulos de Euler (graus) para Quatérnio."""
        # Cria rotações individuais e multiplica (compõe) elas
        cx, sx = np.cos(np.radians(angles_deg[0])/2), np.sin(np.radians(angles_deg[0])/2)
        cy, sy = np.cos(np.radians(angles_deg[1])/2), np.sin(np.radians(angles_deg[1])/2)
        cz, sz = np.cos(np.radians(angles_deg[2])/2), np.sin(np.radians(angles_deg[2])/2)

        # Produto dos quatérnios básicos (ordem Z * Y * X)
        w = cx*cy*cz + sx*sy*sz
        x = sx*cy*cz - cx*sy*sz
        y = cx*sy*cz + sx*cy*sz
        z = cx*cy*sz - sx*sy*cz
        return cls([w, x, y, z])

    # --- Operações Matemáticas ---

    def __mul__(self, other):
        """
        https://app.studyraid.com/en/read/17283/613684/use-hamilton-product-formula
        Implementa o Produto de Hamilton.
        """
        if not isinstance(other, QuaternionRotation):
            raise TypeError("Multiplicação suportada apenas entre QuaternionRotation.")
        
        w1, x1, y1, z1 = self.q
        w2, x2, y2, z2 = other.q

        # Fórmula expandida de Hamilton
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        
        return QuaternionRotation([w, x, y, z])

    def rotate_point(self, p, safe=True):
        """
        http://pajarito.materials.cmu.edu/lectures/Rodrigues-Vectors-Seth-21Mar14.pdf
        Sobrescreve o método da base. Usa a fórmula de Rodrigues para Quatérnios.
        """
        v = np.asarray(p, dtype=float)
        w = self.q[0]
        xyz = self.q[1:] # Parte vetorial do quatérnio
        
        t = 2.0 * np.cross(xyz, v)
        v_rot = v + w * t + np.cross(xyz, t)
        return v_rot

    def as_matrix(self, safe=True):
        """Converte o quatérnio para Matriz de Rotação (para compatibilidade)."""
        if self._R_cache is not None:
            return safe_rotation_matrix(self._R_cache) if safe else self._R_cache

        w, x, y, z = self.q
        
        # Fórmula de conversão Quatérnio -> Matriz 3x3
        xx, yy, zz = x*x, y*y, z*z
        xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z

        R = np.array([
            [1 - 2*(yy + zz),     2*(xy - wz),     2*(xz + wy)],
            [    2*(xy + wz), 1 - 2*(xx + zz),     2*(yz - wx)],
            [    2*(xz - wy),     2*(yz + wx), 1 - 2*(xx + yy)]
        ])

        self._R_cache = R
        return safe_rotation_matrix(R) if safe else R