"""Filtros espaciales 2D y kernels normalizados."""


def convolucion(img, kernel):
    """Convoluciona una imagen 2D real, finita y no vacía.

    El kernel debe ser 2D, real y finito, con alto y ancho positivos e
    impares. Puede ser rectangular. Se invierte en ambos ejes dentro de
    la función. El borde se extiende con `np.pad(..., mode="reflect")`.
    La salida es float64 y conserva la forma de la imagen. Las coordenadas
    son (y, x), con y hacia abajo y x hacia la derecha.

    Un impulso unitario a (k, l) del centro del kernel hace que la
    salida en (y, x) lea la entrada reflejada en (y - k, x - l).

    Lanza ValueError si la imagen o el kernel son inválidos.
    """
    raise NotImplementedError


def kernel_gaussiano(sigma, n):
    """Devuelve un kernel gaussiano centrado de forma (n, n).

    El lado n debe ser un entero positivo e impar. Sigma está en píxeles
    y debe ser real, finito y estrictamente positivo. El kernel es float64
    y se normaliza a suma unitaria dentro de la precisión numérica.

    Lanza ValueError si sigma o n son inválidos.
    """
    raise NotImplementedError


def kernel_promedio(n):
    """Devuelve un kernel uniforme float64 de forma (n, n) y suma unitaria.

    El lado n debe ser un entero positivo e impar. La normalización se
    entiende dentro de la precisión numérica.

    Lanza ValueError si n es inválido.
    """
    raise NotImplementedError


def mediana(img, n):
    """Filtra una imagen 2D real, finita y no vacía por mediana local.

    La ventana es cuadrada y su lado n debe ser un entero positivo e
    impar. El borde se extiende con `np.pad(..., mode="reflect")`.
    La salida es float64 y conserva la forma de la imagen.

    Lanza ValueError si la imagen o n son inválidos.
    """
    raise NotImplementedError
