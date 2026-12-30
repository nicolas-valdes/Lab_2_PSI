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

    Usa 256 bins entre el mínimo y el máximo y calcula la varianza entre
    clases con los centros de los bins, en float64. Devuelve el borde entre
    las clases para que la clase superior incluya los valores iguales al
    umbral. Excluye cortes con clases vacías y en empate elige el primero.

    Si la imagen es constante, devuelve esa intensidad. La imagen original
    se conserva.

    Lanza ValueError si la imagen es inválida.
    """
    valores = _imagen_float64(img)
    minimo = float(valores.min())
    maximo = float(valores.max())
    if minimo == maximo:
        return minimo

    # Reducir el intervalo solo si su amplitud desborda float64.
    escala = 1.0 if np.isfinite(maximo - minimo) else 0.5
    bordes_escalados = np.linspace(escala * minimo, escala * maximo, 257)
    bordes = bordes_escalados / escala
    histograma, _ = np.histogram(valores, bins=bordes)

    # Medir los centros en [0, 1] escala todas las varianzas por el
    # mismo factor y evita desbordamientos al elevar diferencias al cuadrado.
    amplitud = bordes_escalados[-1] - bordes_escalados[0]
    posiciones = (bordes_escalados - bordes_escalados[0]) / amplitud
    centros = 0.5 * (posiciones[:-1] + posiciones[1:])
    conteos = histograma.astype(np.float64)
    momentos = conteos * centros

    # Para cada corte, acumular hasta el bin k a la izquierda y
    # desde el bin k+1 a la derecha.
    peso_inferior = np.cumsum(conteos)[:-1]
    peso_superior = np.cumsum(conteos[::-1])[-2::-1]
    validos = (peso_inferior > 0) & (peso_superior > 0)
    inferior = peso_inferior[validos]
    superior = peso_superior[validos]
    media_inferior = np.cumsum(momentos)[:-1][validos] / inferior
    media_superior = np.cumsum(momentos[::-1])[-2::-1][validos] / superior
    # Usar conteos como pesos omite un factor común al comparar los cortes.
    varianza = inferior * superior * (media_inferior - media_superior) ** 2
    cortes = bordes[1:-1][validos]
    return float(cortes[np.argmax(varianza)])


def binarizar(img, umbral):
    """Devuelve un arreglo booleano con la misma forma de la imagen.

    Aplica `img >= umbral` a una imagen 2D real, finita y no vacía.
    El umbral debe ser un escalar real y finito. La comparación numérica
    se realiza en float64 y la imagen original se conserva.

    Lanza ValueError si la imagen o el umbral son inválidos.
    """
    valores = _imagen_float64(img)
    umbral = np.asarray(umbral)
    if umbral.ndim != 0 or umbral.dtype.kind not in "biuf":
        raise ValueError("umbral debe ser un escalar real y finito")
    limite = float(umbral)
    if not np.isfinite(limite):
        raise ValueError("umbral debe ser un escalar real y finito")

    return valores >= limite


def _imagen_float64(img):
    """Valida y prepara la imagen para las operaciones de umbral."""
    valores = np.asarray(img)
    if valores.ndim != 2 or valores.size == 0 or valores.dtype.kind not in "biuf":
        raise ValueError("img debe ser una imagen 2D real y no vacía")

    valores = valores.astype(np.float64, copy=False)
    if not np.isfinite(valores).all():
        raise ValueError("img debe contener solo valores finitos")
    return valores
