# Tesis de grado 2026 · Capítulo 6

Carlos Andrés Murillo Sánchez · Universidad Nacional de Colombia, sede Manizales

Esta guía acompaña las referencias [39]–[41] de *Aproximación de operadores de evolución lineales mediante flujos neuronales*.
Se añadió después de los experimentos para conservar su trazabilidad. Las revisiones citadas mantienen su historial original.

| Componente | Identificador de Git |
| --- | --- |
| GLSF, grado 1 y 2 | [`d9bb1cbc9747d45a25ef4ff73836487c4e8817fe`](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/d9bb1cbc9747d45a25ef4ff73836487c4e8817fe) |
| Experimentos del capítulo 6 | [`dd2dbd7230957e6398d2f695d540ed3b21f7fa55`](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/tree/dd2dbd7230957e6398d2f695d540ed3b21f7fa55/experiments/tesis_cap6) |
| NGF con cuadratura factorizada para las formas compatibles | [`9bc9fc5cd05fd6d61659d2abe0ad8c1ef7c08936`](https://github.com/cmurillos/Numerical-Galerkin-Field/tree/9bc9fc5cd05fd6d61659d2abe0ad8c1ef7c08936) |

## Cuaderno original

El [cuaderno de Colab](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/blob/dd2dbd7230957e6398d2f695d540ed3b21f7fa55/experiments/tesis_cap6/GLSF_experimentos_cap6.ipynb) instala GLSF en `d9bb1cb`.
Su [declaración de dependencias](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/blob/d9bb1cbc9747d45a25ef4ff73836487c4e8817fe/pyproject.toml)
selecciona NGF en `9bc9fc5`. Los módulos de los experimentos están incluidos en el cuaderno.
El modo `prueba` usa tamaños pequeños. El modo `completo` corresponde al capítulo.

El cuaderno puede reanudar resultados guardados en Google Drive.
Para una ejecución independiente, usa una carpeta nueva en `RAIZ` en una copia del cuaderno.
El entorno de Colab y los tiempos de ejecución pueden cambiar.

## Verificación en un entorno separado

Desde la raíz de una copia que contenga esta guía, usa Git y CPython 3.12.
En Linux con CPU, ejecuta lo siguiente en un entorno nuevo.

```bash
python3.12 -m venv .venv-tesis
source .venv-tesis/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r reproducibility/tesis-2026/requirements.txt
python -m pip check
python reproducibility/tesis-2026/verify.py
```

El [archivo de instalación](requirements.txt) fija ambas revisiones y las versiones
de las dependencias científicas directas. Es un entorno de compatibilidad preparado
para la revisión. El cuaderno original no fijaba todas las dependencias de Colab.
Conserva un entorno independiente para cada proyecto que requiera otra revisión de NGF.
Instalar otra copia editable sobre este entorno puede sustituir la versión de la tesis.

El [verificador](verify.py) comprueba el contenido del cuaderno y sus dos módulos,
lee las revisiones instaladas por pip y compara velocidades y trayectorias cortas
en CPU para calor, onda, KdV y Navier–Stokes 2D. Usa ocho coordenadas y 16 estados
de prueba por ecuación. Se ejecuta sin Drive y sin leer resultados guardados.
La comprobación cubre la compatibilidad numérica básica. Para reproducir las
tablas y figuras completas se debe ejecutar el protocolo del cuaderno.

La [verificación automatizada](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/actions/workflows/tesis-2026.yml)
incluye las pruebas originales de ambos paquetes. Los cambios posteriores de NGF
se prueban en su propio entorno y no sustituyen estas revisiones.

## Versiones de la verificación en Linux

En Linux x86_64 con CPython 3.12.16, puedes instalar el entorno registrado por
[pip freeze durante la verificación de CPU](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/actions/runs/51815542997).
Tras instalar PyTorch desde su índice de CPU, sustituye el paso de instalación de
`requirements.txt` por `python -m pip install -r reproducibility/tesis-2026/linux-cpu-py312.txt`.
Este archivo contiene también las dependencias indirectas y las de prueba.

## Archivo de la tesis

La publicación [Tesis de grado 2026](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/releases/tag/tesis-2026-cap6)
identifica las revisiones con las etiquetas `tesis-2026-glsf`, `tesis-2026-cap6` y `tesis-2026-ngf`.
Para futuras correcciones, conserva estas etiquetas y crea una versión distinta.
El archivo [tesis-2026-verificacion.zip](https://github.com/cmurillos/Galerkin-Least-Squares-Flow/releases/download/tesis-2026-cap6/tesis-2026-verificacion.zip)
contiene los experimentos originales y la verificación independiente.

SHA-256 del archivo publicado

```text
d016679b3a86ba0d70c58b2438501eba129795d06ce4aac24f516c8870d3ae84
```
