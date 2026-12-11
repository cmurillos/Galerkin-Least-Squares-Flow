# Experimentos del capítulo 6 (trabajo de grado)

Esta carpeta reproduce los resultados numéricos del capítulo 6 del trabajo de grado
*Aproximación de operadores de evolución lineales mediante flujos neuronales*
(Carlos Andrés Murillo Sánchez, Universidad Nacional de Colombia, sede Manizales).

Compara el flujo GLSF de este repositorio (commit `d9bb1cb`) con el campo de Galerkin
por cuadratura NGF (`Numerical-Galerkin-Field` @ `9bc9fc5`, la versión que fija
`pyproject.toml`). No modifica ninguno de los dos paquetes.

| Archivo | Contenido |
|---|---|
| `experimentos_tesis.py` | ecuaciones, bases, unidades de experimento y almacenamiento incremental |
| `figuras_tesis.py` | figuras (`pdf`, `png`) y tabla resumen (`tex`, `json`) |
| `GLSF_experimentos_cap6.ipynb` | cuaderno de Colab que instala el paquete, monta Drive y corre todo |

## Ecuaciones

| Ecuación | Dominio | Base | Grado exacto |
|---|---|---|---|
| Calor $u_t=\kappa u_{xx}$, $\kappa=0.02$ | $(0,1)$, Dirichlet | laplaciana P2, 256 celdas | 1 |
| Onda $u_{tt}=u_{xx}$ como sistema $(u,u_t)$ | $(0,1)$, Dirichlet | laplaciana P2 por componente | 1 |
| KdV $u_t+6uu_x+0.008\,u_{xxx}=0$ | toro $[0,2\pi)$ | Fourier sin modo constante, 512 celdas | 2 |
| Navier–Stokes 2D, $\nu=0.004$ | toro $[0,2\pi)\times[0,3\pi/2)$ | Fourier de divergencia nula, malla 32×24 | 2 |

En Navier–Stokes la base de divergencia nula elimina la presión de la forma débil:
$\frac{d}{dt}\langle u,v\rangle=-\langle (u\cdot\nabla)u,v\rangle-\nu\langle\nabla u,\nabla v\rangle$.
Las derivadas de las bases de Fourier se dan en forma cerrada.

## Protocolo

* Trayectorias de referencia: `GalerkinField.solve` (Taylor de orden 4, tolerancia `1e-8`).
  Trayectorias GLSF: `Flow.solve` con el mismo integrador y la misma tolerancia.
* Radio de la bola: $R=1.5\max_t\|z(t)\|$ sobre los tres datos iniciales de cada ecuación
  (en el barrido en $N$, $R=1.5\max\|z(0)\|$).
* Error del campo: RMS relativo sobre 512 estados uniformes en la bola, distintos de los de ajuste.
* Número de estados de ajuste: $n=4m$, con $m=\binom{N+d}{d}$ funciones; el barrido en $n$ usa
  $n/m\in\{1,1.25,1.5,2,3,4,6,10\}$ (GLSF exige $n\ge m$).
* Coste: $p$ = tiempo de `System.fit` menos el de construir el campo NGF; $\tau$ = tiempo medio
  por trayectoria; $q^\star=\lceil p/(\tau_{\mathrm{NGF}}-\tau_{\mathrm{GLSF}})\rceil$.

## Superficies de coste

Para cada ecuación, con el grado que reproduce el campo, un barrido denso en $N$ y en la malla
(número de puntos de cuadratura $Q$) mide el tiempo por evaluación de NGF, la memoria de sus tablas
y la preparación $p$ de GLSF; otro barrido en $N$ y en el tamaño del lote mide los segundos por
estado de NGF y GLSF. El tiempo por evaluación de GLSF depende solo de $N$ y del grado, así que se
mide una vez por $N$. En Navier–Stokes las mallas llegan hasta 28×21 para que NGF conserve su
evaluación factorizada (límite `max_intermediate_entries` por defecto) en toda la grilla, hasta
$N = 56$; si algún punto la pierde, se marca y en él no se ajusta GLSF.

## Uso

Abrir el cuaderno en Colab y ejecutar todo. Cada unidad se guarda en
`MyDrive/GLSF_tesis_cap6/resultados_<modo>/datos/*.pkl` apenas termina; al volver a
ejecutar, lo guardado no se recalcula.
