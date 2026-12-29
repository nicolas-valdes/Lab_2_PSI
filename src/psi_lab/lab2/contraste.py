"""Estiramientos de intensidad para visualización."""


def estiramiento(img, modo, gamma=1.0):
    """Estira una imagen 2D real, finita y no vacía al intervalo [0, 1].

    `lineal` resta el mínimo y divide por el rango. `gamma` eleva ese
    resultado a un exponente positivo y finito. `log` divide
    `log1p(img - minimo)` por `log1p(maximo - minimo)` y admite un
    mínimo negativo. `ecualizacion` usa un histograma de 256 bins.

    La salida es float64 y tiene la forma de la entrada. Una imagen
    constante produce ceros en los cuatro modos. El resultado sirve
    para visualización y puede cambiar los cocientes de flujo.

    Lanza ValueError si la imagen, el modo o el gamma aplicable son inválidos.
    """
    raise NotImplementedError
