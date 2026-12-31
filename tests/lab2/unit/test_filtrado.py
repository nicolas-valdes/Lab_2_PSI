"""Pruebas unitarias de filtrado espacial."""

import numpy as np
import pytest

from psi_lab.lab2.filtrado import convolucion, kernel_gaussiano, kernel_promedio, mediana


def test_convolucion_con_impulso_centrado_es_identidad():
    imagen = np.arange(20, dtype=np.int16).reshape(4, 5) - 10
    kernel = np.zeros((3, 3))
    kernel[1, 1] = 1

    salida = convolucion(imagen, kernel)

    np.testing.assert_array_equal(salida, imagen)
    assert salida.dtype == np.float64


def test_convolucion_con_impulso_desplazado_mueve_en_el_sentido_del_kernel():
    imagen = np.zeros((6, 7))
    imagen[2, 3] = 7
    kernel = np.zeros((3, 3))
    kernel[2, 0] = 1
    esperada = np.zeros_like(imagen)
    esperada[3, 2] = 7

    np.testing.assert_array_equal(convolucion(imagen, kernel), esperada)


def test_convolucion_rectangular_asimetrica_invierte_ambos_ejes():
    imagen = np.zeros((7, 11))
    imagen[3, 5] = 1
    kernel = np.array([[1, 0, 2, 0, 3], [0, 4, 0, 0, 0], [-1, 0, 0, 5, 0]])
    esperada = np.zeros_like(imagen)
    esperada[2:5, 3:8] = kernel

    np.testing.assert_array_equal(convolucion(imagen, kernel), esperada)


def test_convolucion_refleja_el_borde_en_ambos_ejes():
    imagen = np.array([[1, 2, 4], [8, 16, 32]])

    salida = convolucion(imagen, np.ones((3, 3)))

    np.testing.assert_array_equal(salida, [[85, 119, 136], [50, 70, 80]])


@pytest.mark.parametrize("n", [1, 3, 7])
def test_kernel_gaussiano_es_cuadrado_simetrico_y_normalizado(n):
    kernel = kernel_gaussiano(1.5, n)

    assert kernel.shape == (n, n)
    assert kernel.dtype == np.float64
    assert kernel.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(kernel, kernel[::-1, :])
    np.testing.assert_array_equal(kernel, kernel[:, ::-1])
    np.testing.assert_array_equal(kernel, kernel.T)


def test_kernel_gaussiano_interpreta_sigma_en_pixeles():
    kernel = kernel_gaussiano(1.0, 3)

    assert kernel[1, 0] / kernel[1, 1] == pytest.approx(np.exp(-0.5))
    assert kernel[0, 0] / kernel[1, 1] == pytest.approx(np.exp(-1.0))


def test_kernel_gaussiano_con_sigma_muy_pequeno_es_un_impulso():
    sigma = np.finfo(np.float64).tiny
    esperado = np.zeros((3, 3))
    esperado[1, 1] = 1

    np.testing.assert_array_equal(kernel_gaussiano(sigma, 3), esperado)


@pytest.mark.parametrize("n", [1, 3, 7])
def test_kernel_promedio_es_cuadrado_uniforme_y_normalizado(n):
    kernel = kernel_promedio(n)

    assert kernel.shape == (n, n)
    assert kernel.dtype == np.float64
    assert kernel.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(kernel, np.full((n, n), 1.0 / (n * n)))


@pytest.mark.parametrize("kernel", [kernel_gaussiano(1.5, 5), kernel_promedio(5)])
def test_convolucion_normalizada_conserva_imagen_constante(kernel):
    imagen = np.full((3, 4), -7.0)

    np.testing.assert_allclose(convolucion(imagen, kernel), imagen)


def test_mediana_elimina_un_impulso_aislado():
    imagen = np.full((5, 7), 3, dtype=np.int16)
    imagen[2, 3] = 300

    salida = mediana(imagen, 3)

    np.testing.assert_array_equal(salida, np.full(imagen.shape, 3.0))
    assert salida.dtype == np.float64


def test_mediana_refleja_el_borde():
    imagen = np.array([[1, 2, 100], [3, 4, 5]])

    salida = mediana(imagen, 3)

    # La ventana de esta esquina contiene las filas [4, 3, 4], [2, 1, 2], [4, 3, 4].
    assert salida[0, 0] == 3.0


def test_filtros_conservan_los_arreglos_originales():
    imagen = np.arange(12, dtype=np.float64).reshape(3, 4)
    kernel = np.array([[0.0, 2.0, -1.0]])
    imagen_original = imagen.copy()
    kernel_original = kernel.copy()

    convolucion(imagen, kernel)
    mediana(imagen, 3)

    np.testing.assert_array_equal(imagen, imagen_original)
    np.testing.assert_array_equal(kernel, kernel_original)


@pytest.mark.parametrize("operacion, argumento", [(convolucion, [[1]]), (mediana, 3)])
@pytest.mark.parametrize(
    "imagen",
    [np.empty((0, 2)), [1, 2], [[1j]], [["1"]], [[np.inf]], [[np.nan]]],
    ids=["vacia", "1d", "compleja", "texto", "infinita", "nan"],
)
def test_filtros_rechazan_imagen_invalida(imagen, operacion, argumento):
    with pytest.raises(ValueError):
        operacion(imagen, argumento)


@pytest.mark.parametrize(
    "kernel", [np.empty((0, 3)), np.ones((2, 3)), np.ones((3, 2)), [1], [[1j]], [[np.inf]]],
    ids=["vacio", "alto-par", "ancho-par", "1d", "complejo", "infinito"],
)
def test_convolucion_rechaza_kernel_invalido(kernel):
    with pytest.raises(ValueError):
        convolucion([[1, 2], [3, 4]], kernel)


@pytest.mark.parametrize("n", [0, -3, 2, 3.0, True, [3]])
def test_kernels_y_mediana_rechazan_lado_invalido(n):
    with pytest.raises(ValueError):
        kernel_gaussiano(1.0, n)
    with pytest.raises(ValueError):
        kernel_promedio(n)
    with pytest.raises(ValueError):
        mediana([[1]], n)


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.inf, np.nan, 1j, "1", [1]])
def test_kernel_gaussiano_rechaza_sigma_invalido(sigma):
    with pytest.raises(ValueError):
        kernel_gaussiano(sigma, 3)
