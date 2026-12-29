"""Prueba de integración del flujo completo con una imagen sintética."""

import pytest


@pytest.mark.skip(reason="Pendiente: requiere inyectar y catalogo implementados")
def test_two_point_sources_disk_and_line():
    """Dos puntuales, un disco ancho y una recta.

    El catálogo debe devolver las dos puntuales en columnas (y, x, S) y una
    máscara que cubra el disco y no las puntuales.
    """
