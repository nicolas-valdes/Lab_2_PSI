"""Pruebas unitarias de la estimación robusta del ruido."""

import numpy as np
import pytest

from psi_lab.lab2.umbral import sigma_mad


def test_sigma_mad_aproxima_sigma_de_ruido_normal_estandar():
    rng = np.random.default_rng(0)
    ruido = rng.standard_normal((128, 128))

    assert sigma_mad(ruido) == pytest.approx(1.0, rel=0, abs=0.05)


def test_sigma_mad_escalado_con_mediana_par():
    imagen = np.array([[0, 1], [3, 6]], dtype=np.uint8)

    assert sigma_mad(imagen) == pytest.approx(1.4826 * 1.5)


def test_sigma_mad_aplica_la_mascara_a_ambas_medianas():
    imagen = np.array([[100, -5, 200], [-2, 300, 4]], dtype=np.float32)
    mascara = np.array([[False, True, False], [True, False, True]])

    assert sigma_mad(imagen, mascara) == pytest.approx(1.4826 * 3)


def test_sigma_mad_es_cero_para_una_imagen_constante():
    assert sigma_mad(np.full((3, 2), -4.0)) == 0.0


def test_sigma_mad_no_modifica_la_imagen_original():
    imagen = np.array([[8.0, 1.0], [-2.0, 3.0]], dtype=np.float64)
    original = imagen.copy()

    sigma_mad(imagen)
    np.testing.assert_array_equal(imagen, original)


@pytest.mark.parametrize(
    "imagen",
    [
        np.empty((0, 2)),
        np.zeros(3),
        np.array([[1 + 0j]]),
        np.array([["1"]]),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
    ],
    ids=["vacia", "una-dimension", "compleja", "texto", "nan", "infinito"],
)
def test_sigma_mad_rechaza_imagen_invalida(imagen):
    with pytest.raises(ValueError):
        sigma_mad(imagen)


@pytest.mark.parametrize(
    "mascara",
    [
        np.ones((2, 2), dtype=np.uint8),
        np.ones((1, 2), dtype=bool),
        np.zeros((2, 2), dtype=bool),
    ],
    ids=["no-booleana", "forma-distinta", "sin-pixeles-seleccionados"],
)
def test_sigma_mad_rechaza_mascara_invalida(mascara):
    with pytest.raises(ValueError):
        sigma_mad(np.ones((2, 2)), mascara)


def test_sigma_mad_rechaza_no_finitos_fuera_de_la_mascara():
    imagen = np.array([[1.0, np.nan]])
    mascara = np.array([[True, False]])

    with pytest.raises(ValueError):
        sigma_mad(imagen, mascara)
