# Lab_2_PSI

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Interfaz

| Módulo | Firma | Entrada | Salida |
| --- | --- | --- | --- |
| `psi_lab.lab2.catalogo` | `catalogo(imagen, haz, haz_primario)` | Arreglos 2D; imagen en Jy/beam | `compactas` `(N, 3)` = `(y, x, S)`, `S` en Jy/beam; `mascara` booleana con la forma de la imagen |
