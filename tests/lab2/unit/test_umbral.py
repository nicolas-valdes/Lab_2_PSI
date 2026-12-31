"""Pruebas unitarias de estimación de ruido y umbralización."""

import numpy as np
import pytest

from psi_lab.lab2.umbral import binarizar, sigma_mad, umbral_otsu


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


def test_otsu_separa_dos_mesetas():
    imagen = np.array([[0, 0, 256, 256], [0, 0, 256, 256]])

    umbral = umbral_otsu(imagen)

    assert 0 < umbral < 256
    np.testing.assert_array_equal(binarizar(imagen, umbral), imagen == 256)


def test_otsu_admite_intensidades_negativas():
    imagen = np.array([[-7.0, -6.0], [-2.0, -1.0]], dtype=np.float32)

    umbral = umbral_otsu(imagen)

    assert -6 < umbral < -2
    np.testing.assert_array_equal(
        binarizar(imagen, umbral), [[False, False], [True, True]]
    )


def test_otsu_y_binarizacion_reproducen_el_corte_del_histograma():
    imagen = np.array([[0, 1, 30, 31], [31, 180, 181, 256]], dtype=np.float64)
    histograma, bordes = np.histogram(imagen, bins=256)

    umbral = umbral_otsu(imagen)
    mascara = binarizar(imagen, umbral)

    # El corte óptimo separa los cinco píxeles bajos de los tres altos.
    assert umbral == bordes[32]
    assert mascara.sum() == histograma[32:].sum() == 3
    np.testing.assert_array_equal(mascara, [[False] * 4, [False, True, True, True]])


def test_otsu_devuelve_la_intensidad_de_una_imagen_constante():
    imagen = np.full((2, 3), -4.25)

    umbral = umbral_otsu(imagen)

    assert umbral == -4.25
    assert binarizar(imagen, umbral).all()


def test_otsu_elige_el_primer_corte_en_empate_exacto():
    # Los cortes junto a los extremos tienen igual varianza por simetría.
    imagen = np.array([[0, 127], [128, 256]], dtype=np.float64)

    assert umbral_otsu(imagen) == 1.0


def test_otsu_admite_un_intervalo_con_amplitud_mayor_que_float64():
    limite = np.finfo(np.float64).max
    imagen = np.array([[-limite, limite]])

    umbral = umbral_otsu(imagen)

    assert -limite < umbral < limite
    np.testing.assert_array_equal(binarizar(imagen, umbral), [[False, True]])


def test_binarizar_incluye_la_igualdad_y_conserva_forma():
    imagen = np.array([[-3, -2, -1], [1, -2, -4]])

    mascara = binarizar(imagen, -2)

    assert mascara.dtype == np.bool_
    assert mascara.shape == imagen.shape
    np.testing.assert_array_equal(mascara, [[False, True, True], [True, True, False]])


def test_otsu_y_binarizacion_no_modifican_la_imagen():
    imagen = np.array([[11.0, -1.0, 1.0], [0.0, 7.0, 3.0]])
    original = imagen.copy()

    umbral = umbral_otsu(imagen)
    np.testing.assert_array_equal(imagen, original)
    binarizar(imagen, umbral)
    np.testing.assert_array_equal(imagen, original)


@pytest.mark.parametrize(
    "operacion, argumentos", [(umbral_otsu, ()), (binarizar, (0,))]
)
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
def test_otsu_y_binarizacion_rechazan_imagen_invalida(imagen, operacion, argumentos):
    with pytest.raises(ValueError):
        operacion(imagen, *argumentos)


@pytest.mark.parametrize("umbral", [[1], 1 + 0j, "1", np.nan, np.inf, None])
def test_binarizar_rechaza_umbral_invalido(umbral):
    with pytest.raises(ValueError):
        binarizar(np.ones((2, 2)), umbral)
