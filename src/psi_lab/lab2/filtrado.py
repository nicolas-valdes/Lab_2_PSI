"""Filtros espaciales 2D y kernels normalizados."""

import numpy as np


def convolucion(img, kernel):
    """Convoluciona una imagen 2D real, finita y no vacía.

    El kernel debe ser 2D, real y finito, con alto y ancho positivos e
    impares. Puede ser rectangular. Se invierte en ambos ejes dentro de
    la función. El borde se extiende con `np.pad(..., mode="reflect")`.
    La salida es float64 y conserva la forma de la imagen. Las coordenadas
    son (y, x), con y hacia abajo y x hacia la derecha.

    Un impulso unitario a (k, l) del centro del kernel hace que la
    salida en (y, x) lea la entrada reflejada en (y - k, x - l).
    Los arreglos de entrada se conservan.

    Lanza ValueError si la imagen o el kernel son inválidos.
    """
    imagen = _arreglo_float64(img, "img")
    nucleo = _arreglo_float64(kernel, "kernel")
    alto, ancho = nucleo.shape
    if alto % 2 == 0 or ancho % 2 == 0:
        raise ValueError("el alto y el ancho del kernel deben ser impares")

    margen_y, margen_x = alto // 2, ancho // 2
    extendida = np.pad(
        imagen, ((margen_y, margen_y), (margen_x, margen_x)), mode="reflect"
    )
    invertido = nucleo[::-1, ::-1]
    filas, columnas = imagen.shape
    salida = np.zeros_like(imagen)
    for y in range(alto):
        for x in range(ancho):
            salida += invertido[y, x] * extendida[y : y + filas, x : x + columnas]
    return salida


def kernel_gaussiano(sigma, n):
    """Devuelve un kernel gaussiano centrado de forma (n, n).

    El lado n debe ser un entero positivo e impar. Sigma está en píxeles
    y debe ser real, finito y estrictamente positivo. El kernel es float64
    y se normaliza a suma unitaria dentro de la precisión numérica.

    Lanza ValueError si sigma o n son inválidos.
    """
    n = _lado_impar(n)
    sigma = np.asarray(sigma)
    if sigma.ndim != 0 or sigma.dtype.kind not in "iuf":
        raise ValueError("sigma debe ser un escalar real, positivo y finito")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma debe ser un escalar real, positivo y finito")

    radio = n // 2
    eje = np.arange(-radio, radio + 1, dtype=np.float64)
    # Si sigma es muy pequeño, los pesos fuera del centro tienden a cero.
    with np.errstate(over="ignore", under="ignore"):
        perfil = np.exp(-0.5 * (eje / sigma) ** 2)
        nucleo = perfil[:, None] * perfil[None, :]
    return nucleo / nucleo.sum()


def kernel_promedio(n):
    """Devuelve un kernel uniforme float64 de forma (n, n) y suma unitaria.

    El lado n debe ser un entero positivo e impar. La normalización se
    entiende dentro de la precisión numérica.

    Lanza ValueError si n es inválido.
    """
    n = _lado_impar(n)
    return np.full((n, n), 1.0 / (n * n), dtype=np.float64)


def mediana(img, n):
    """Filtra una imagen 2D real, finita y no vacía por mediana local.

    La ventana es cuadrada y su lado n debe ser un entero positivo e
    impar. El borde se extiende con `np.pad(..., mode="reflect")`.
    La salida es float64 y conserva la forma de la imagen. La imagen
    original se conserva.

    Lanza ValueError si la imagen o n son inválidos.
    """
    imagen = _arreglo_float64(img, "img")
    n = _lado_impar(n)
    extendida = np.pad(imagen, n // 2, mode="reflect")
    ventanas = np.lib.stride_tricks.sliding_window_view(extendida, (n, n))

    filas, columnas = imagen.shape
    salida = np.empty_like(imagen)
    # La mediana copia las ventanas que reduce. Procesarlas por filas
    # limita cada bloque a cerca de un millón de muestras o a una fila.
    filas_por_bloque = max(1, 1_000_000 // (columnas * n * n))
    for inicio in range(0, filas, filas_por_bloque):
        fin = inicio + filas_por_bloque
        salida[inicio:fin] = np.median(ventanas[inicio:fin], axis=(-2, -1))
    return salida


def _arreglo_float64(arreglo, nombre):
    arreglo = np.asarray(arreglo)
    if arreglo.ndim != 2 or arreglo.size == 0 or arreglo.dtype.kind not in "biuf":
        raise ValueError(f"{nombre} debe ser un arreglo 2D real y no vacío")
    arreglo = arreglo.astype(np.float64, copy=False)
    if not np.isfinite(arreglo).all():
        raise ValueError(f"{nombre} debe contener solo valores finitos")
    return arreglo


def _lado_impar(n):
    n = np.asarray(n)
    if n.ndim != 0 or n.dtype.kind not in "iu":
        raise ValueError("n debe ser un entero positivo e impar")
    n = int(n)
    if n <= 0 or n % 2 == 0:
        raise ValueError("n debe ser un entero positivo e impar")
    return n
