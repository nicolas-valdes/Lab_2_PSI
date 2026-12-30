"""Pruebas unitarias de la interfaz del catálogo."""

import inspect

from psi_lab.lab2.catalogo import catalogo


def test_catalogo_keeps_required_signature():
    parameters = list(inspect.signature(catalogo).parameters)

    assert parameters == ["imagen", "haz", "haz_primario"]
