"""Pruebas unitarias de los estiramientos de intensidad."""

import numpy as np
import pytest

from psi_lab.lab2.contraste import estiramiento


MODOS = ("lineal", "gamma", "log", "ecualizacion")


def test_lineal_manda_minimo_y_maximo_a_cero_y_uno():
    imagen = np.array([[1, -7, 4], [-2, 9, 5]], dtype=np.int16)

    salida = estiramiento(imagen, "lineal")

    assert salida.flat[imagen.argmin()] == 0.0
    assert salida.flat[imagen.argmax()] == 1.0


def test_gamma_uno_coincide_con_lineal():
    imagen = np.array([[0.0, -2.5, 1.0], [1.5, 5.0, 3.0]])

    np.testing.assert_array_equal(
        estiramiento(imagen, "gamma", gamma=1.0), estiramiento(imagen, "lineal")
    )


@pytest.mark.parametrize("gamma, esperado", [(0.5, 0.5), (2.0, 0.0625)])
def test_gamma_aplica_el_exponente_al_nivel_lineal(gamma, esperado):
    imagen = np.array([[-4.0, -2.0, 4.0]])

    salida = estiramiento(imagen, "gamma", gamma=gamma)

    np.testing.assert_allclose(salida, [[0.0, esperado, 1.0]])


def test_log_admite_intensidades_negativas():
    imagen = np.array([[-9.0, -7.0, -1.0]])

    salida = estiramiento(imagen, "log")

    # Las diferencias respecto del mínimo son 0, 2 y 8.
    np.testing.assert_allclose(salida, [[0.0, 0.5, 1.0]])


@pytest.mark.parametrize("modo", MODOS)
def test_imagen_constante_produce_ceros(modo):
    imagen = np.full((2, 3), -5.0, dtype=np.float32)

    salida = estiramiento(imagen, modo, gamma=2.0)

    np.testing.assert_array_equal(salida, np.zeros((2, 3)))
    assert salida.dtype == np.float64


def test_ecualizacion_de_rampa_es_no_decreciente():
    rampa = np.arange(512).reshape(16, 32)

    salida = estiramiento(rampa, "ecualizacion").ravel()

    assert np.all(np.diff(salida) >= 0.0)
    assert salida[0] == 2 / 512
    assert salida[-1] == 1.0


def test_ecualizacion_asigna_el_acumulado_del_bin_a_cada_pixel():
    imagen = np.array([[-1.0, -0.995], [0.0, 3.0]])

    salida = estiramiento(imagen, "ecualizacion")

    np.testing.assert_array_equal(salida, [[0.5, 0.5], [0.75, 1.0]])


@pytest.mark.parametrize("modo", MODOS)
def test_estiramiento_conserva_forma_rango_e_imagen_original(modo):
    imagen = np.array([[2.0, -2.0, 7.0], [1.0, 5.0, -4.0]], dtype=np.float64)
    original = imagen.copy()

    salida = estiramiento(imagen, modo, gamma=0.75)

    assert salida.shape == imagen.shape
    assert salida.dtype == np.float64
    assert np.all((0.0 <= salida) & (salida <= 1.0))
    np.testing.assert_array_equal(imagen, original)


@pytest.mark.parametrize("modo", MODOS)
def test_estiramiento_admite_un_rango_que_desborda_float64(modo):
    limite = np.finfo(np.float64).max
    imagen = np.array([[-limite, 0.0, limite]])

    salida = estiramiento(imagen, modo)

    assert np.all((0.0 <= salida) & (salida <= 1.0))
    assert salida[0, 0] < salida[0, 1] < salida[0, 2] == 1.0


@pytest.mark.parametrize(
    "imagen",
    [
        np.empty((0, 2)),
        np.zeros(3),
        np.zeros((2, 2, 2)),
        np.array([[1 + 0j]]),
        np.array([["1"]]),
        np.array([[0.0, np.nan]]),
        np.array([[0.0, np.inf]]),
    ],
    ids=["vacia", "1d", "3d", "compleja", "texto", "nan", "infinito"],
)
def test_estiramiento_rechaza_imagen_invalida(imagen):
    with pytest.raises(ValueError):
        estiramiento(imagen, "lineal")


@pytest.mark.parametrize("modo", ["desconocido", None, ["lineal"]])
def test_estiramiento_rechaza_modo_invalido(modo):
    with pytest.raises(ValueError):
        estiramiento(np.ones((1, 2)), modo)


@pytest.mark.parametrize("gamma", [0, -1, np.inf, np.nan, 1 + 0j, "2", [2]])
def test_estiramiento_rechaza_gamma_invalido_incluso_con_imagen_constante(gamma):
    with pytest.raises(ValueError):
        estiramiento(np.ones((1, 2)), "gamma", gamma=gamma)


def test_gamma_solo_se_valida_en_su_modo():
    np.testing.assert_array_equal(
        estiramiento([[1, 2]], "lineal", gamma=None), [[0.0, 1.0]]
    )
