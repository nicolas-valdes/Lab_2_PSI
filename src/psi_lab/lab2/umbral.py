"""Estimación robusta del ruido y umbralización de imágenes."""

import numpy as np


def sigma_mad(img, mascara=None):
    """Estima sigma en una imagen 2D real, finita y no vacía.

    Devuelve un escalar calculado en float64 como 1.4826 veces la mediana
    de las desviaciones absolutas respecto de la mediana. Con una máscara
    booleana de la misma forma, ambas medianas se calculan solo con los
    píxeles marcados True. Con None se usa toda la imagen. El factor
    1.4826 expresa el estimador en la escala de sigma para ruido normal.
    La imagen original se conserva.

    Lanza ValueError si la imagen o la máscara son inválidas o si la
    selección está vacía.
    """
    valores = np.asarray(img)
    if valores.ndim != 2 or valores.size == 0 or valores.dtype.kind not in "biuf":
        raise ValueError("img debe ser una imagen 2D real y no vacía")

    valores = valores.astype(np.float64, copy=False)
    if not np.isfinite(valores).all():
        raise ValueError("img debe contener solo valores finitos")

    if mascara is not None:
        mascara = np.asarray(mascara)
        if mascara.dtype != np.bool_ or mascara.shape != valores.shape:
            raise ValueError("mascara debe ser booleana y tener la misma forma que img")
        valores = valores[mascara]
        if valores.size == 0:
            raise ValueError("mascara debe seleccionar al menos un píxel")

    centro = np.median(valores)
    desviaciones = np.abs(valores - centro)
    return float(1.4826 * np.median(desviaciones))


def umbral_otsu(img):
    """Devuelve un umbral escalar para una imagen 2D real, finita y no vacía.

    Usa un histograma de 256 bins y maximiza la varianza entre clases.
    Los cálculos se realizan en float64 y el umbral queda en la escala
    de intensidades de la imagen.

    Si la imagen tiene dos mesetas constantes con niveles distintos,
    el umbral queda estrictamente entre ellos y los separa al binarizar.

    Lanza ValueError si la imagen es inválida.
    """
    raise NotImplementedError


def binarizar(img, umbral):
    """Devuelve un arreglo booleano con la misma forma de la imagen.

    Aplica `img >= umbral` a una imagen 2D real, finita y no vacía.
    El umbral debe ser un escalar real y finito. La comparación numérica
    se realiza en float64.

    Lanza ValueError si la imagen o el umbral son inválidos.
    """
    raise NotImplementedError
