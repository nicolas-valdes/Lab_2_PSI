"""Catálogo de fuentes compactas y máscara de emisión extendida."""


def catalogo(imagen, haz, haz_primario):
    """Construye el catálogo de un campo de radio.

    Las tres entradas son arreglos 2D. La imagen está en Jy/beam, el haz
    está normalizado a 1 en su pico y el haz primario es una atenuación
    multiplicativa normalizada a 1 en su máximo.

    Devuelve (compactas, mascara). `compactas` es un arreglo float de forma
    (N, 3) con columnas y, x y flujo intrínseco, ordenado por flujo
    decreciente; sin fuentes, la forma es (0, 3). `mascara` es un arreglo
    booleano con la forma de la imagen, True en la emisión extendida y
    False en las fuentes compactas.

    Las coordenadas están en píxeles: eje 0 = y, eje 1 = x.
    """
    raise NotImplementedError
