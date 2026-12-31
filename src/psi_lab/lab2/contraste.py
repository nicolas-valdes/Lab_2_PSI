"""Estiramientos de intensidad para visualización."""

import numpy as np


def estiramiento(img, modo, gamma=1.0):
    """Estira una imagen 2D real, finita y no vacía al intervalo [0, 1].

    `lineal` resta el mínimo y divide por el rango. `gamma` eleva ese
    resultado a un exponente positivo y finito. `log` divide
    `log1p(img - minimo)` por `log1p(maximo - minimo)` y admite un
    mínimo negativo. `ecualizacion` usa la distribución acumulada de un
    histograma de 256 bins.

    La salida es float64 y tiene la forma de la entrada. Una imagen
    constante produce ceros en los cuatro modos. El resultado sirve
    para visualización y puede cambiar los cocientes de flujo. La imagen
    original se conserva.

    Lanza ValueError si la imagen, el modo o el gamma aplicable son inválidos.
    """
    valores = np.asarray(img)
    if valores.ndim != 2 or valores.size == 0 or valores.dtype.kind not in "biuf":
        raise ValueError("img debe ser una imagen 2D real y no vacía")

    valores = valores.astype(np.float64, copy=False)
    if not np.isfinite(valores).all():
        raise ValueError("img debe contener solo valores finitos")

    if not isinstance(modo, str) or modo not in ("lineal", "gamma", "log", "ecualizacion"):
        raise ValueError("modo debe ser lineal, gamma, log o ecualizacion")

    if modo == "gamma":
        exponente = np.asarray(gamma)
        if exponente.ndim != 0 or exponente.dtype.kind not in "biuf":
            raise ValueError("gamma debe ser un escalar real, positivo y finito")
        gamma = float(exponente)
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma debe ser un escalar real, positivo y finito")

    minimo = float(valores.min())
    maximo = float(valores.max())
    if minimo == maximo:
        return np.zeros_like(valores)

    # Reducir el intervalo solo si su amplitud desborda float64.
    escala = 1.0
    if not np.isfinite(maximo - minimo):
        escala = 0.5
        valores = valores * escala
        minimo *= escala
        maximo *= escala

    if modo == "ecualizacion":
        bordes = np.linspace(minimo, maximo, 257)
        histograma, _ = np.histogram(valores, bins=bordes)
        acumulado = np.cumsum(histograma, dtype=np.float64)
        acumulado /= acumulado[-1]
        indices = np.digitize(valores, bordes[1:-1])
        return acumulado[indices]

    desplazada = valores - minimo
    rango = maximo - minimo
    if modo == "log":
        if escala == 1.0:
            return np.log1p(desplazada) / np.log1p(rango)
        # log1p(d / escala) = log(escala + d) - log(escala).
        log_escala = np.log(escala)
        return (np.log(escala + desplazada) - log_escala) / (
            np.log(escala + rango) - log_escala
        )

    lineal = desplazada / rango
    if modo == "gamma":
        return lineal ** gamma
    return lineal
