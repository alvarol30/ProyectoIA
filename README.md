# ProyectoIA

Aplicación web para el análisis foliar de manzano, maíz, pimiento morrón, papa y tomate. Selecciona el cultivo y sube una foto para consultar las posibles condiciones de la hoja.

## Ejecutar ProyectoIA en Windows

Desde la raíz del repositorio, abre PowerShell con Python 3.11:

```powershell
py -3.11 -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Los modelos y sus archivos de configuración se incluyen en el repositorio. Instala [Git LFS](https://git-lfs.com/) y ejecuta `git lfs pull` desde la raíz para descargar los archivos de los modelos. Para usar otra ubicación, define `ARTIFACTS_DIR` antes de iniciar la API.

En una terminal, desde la raíz:

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

En una segunda terminal, desde la raíz:

```powershell
.\backend\.venv\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1 --directory frontend
```

Abre [la aplicación](http://127.0.0.1:5500/) para subir una imagen o [Swagger](http://127.0.0.1:8000/docs) para probar todos los endpoints. [El endpoint de salud](http://127.0.0.1:8000/health) debe mostrar `model_loaded: true`. Si muestra `false`, revisa la ruta de los artefactos y el registro de arranque.

## Cómo funciona

El usuario selecciona el cultivo y sube una foto de hoja por análisis.
Los cultivos admitidos son manzano, maíz, pimiento morrón, papa y tomate.

Para papa, MobileNetV2 devuelve «Signos compatibles con tizón», «Sin signos
claros de tizón en la foto» o «Imagen no concluyente». La última respuesta
pide otra foto. En la evaluación de Bengala, 191 de 240 imágenes recibieron
una respuesta concluyente. De las 160 fotos etiquetadas con síntomas,
143 recibieron una alerta y 17 quedaron sin conclusión. Ocho de las
80 fotos sanas recibieron una alerta. Se usaron etiquetas visuales de
una sola localidad. Los demás cultivos usan ResNet50 para estimar posibles
condiciones del cultivo indicado. Las cifras de papa corresponden solo
al modelo y la colección evaluados.

## Contrato de la API

| Endpoint | Entrada y respuesta |
| --- | --- |
| `GET /health` | Estado del modelo general. |
| `GET /model` | Clases, formatos y límites. |
| `POST /predict` | Una imagen en `file` y el cultivo obligatorio en `crop`, mediante multipart. |

Usa un identificador de cultivo de `GET /model`, como `Potato`. Si falta
el cultivo o el identificador es desconocido, la API devuelve HTTP 422.
Si falta el modelo correspondiente, devuelve HTTP 503.

La API acepta JPEG, PNG y WebP, hasta 10 MB por imagen de forma
predeterminada y 25 megapíxeles. Admite los orígenes locales de los
puertos 3000 y 5500. Consulta `backend/.env.example` para configurarlos.

## Entrenamiento y evaluación

Descarga [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) y descomprime las imágenes en color. Desde `backend`, pasa al script la carpeta que contiene `color`:

```powershell
.\.venv\Scripts\python.exe scripts\train_resnet.py --dataset-dir "D:\datos\plantvillage dataset" --max-per-class 300 --epochs 15 --fine-tune-epochs 10
```

El script genera `resnet50.keras`, `class_names.json`, `metrics.json` e `history.json` en `backend/artifacts/`. Usa `--artifacts-dir` para guardar una ejecución aparte.

Para evaluar fotos externas, ponlas en subcarpetas con las clases de `GET /model`, por ejemplo `fotos/Tomato___Late_blight`. Desde `backend`:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py --images-dir "D:\fotos" --output-dir "D:\resultados"
```

El CSV incluye la clase esperada (si existe), la predicción y las tres primeras clases. Los [experimentos, resultados y pasos de Colab](docs/evaluacion.md) explican qué se probó y por qué se conservó el ResNet50.

## Interpretación del resultado

Usa una foto de una hoja de uno de los cinco cultivos. La puntuación expresa la salida del clasificador entre sus 23 clases. Fotos de otros cultivos u objetos también pueden recibir una clase con puntuación alta. Los resultados de fotos de campo sirven para evaluar la aplicación y no constituyen un diagnóstico agronómico.

### Detección orientativa de tizón en papa

Al seleccionar **Papa**, la API usa MobileNetV2 y devuelve «Sin signos claros de
tizón en la foto», «Signos compatibles con tizón» o «Imagen no concluyente».
La API devuelve `confidence: null` y una lista `top_3` vacía en este modo.

Coloca `papa_ajuste_visual.keras` y `papa_umbrales.json` en el directorio de
artefactos del backend. El archivo de umbrales incluye la huella del modelo
evaluado. Reinicia el backend tras colocar ambos archivos.

La evaluación de Bengala usa 240 fotos externas y trata las categorías de
mancha foliar de los autores como referencia operativa de síntomas. Es una
muestra de una localidad con etiquetas publicadas sin confirmación de
laboratorio. Consulta las [métricas](docs/resultados/papa-bengala.json) y
el [dataset de Bengala](https://data.mendeley.com/datasets/mwbwbdzz7z/1).

## Despliegue automático en Vercel

Importa este repositorio desde Vercel con el preset **FastAPI** y la raíz
del repositorio como directorio del proyecto. Configura `master` como rama
de producción. En **Settings → Git**, habilita **Git LFS** para que Vercel
descargue los dos archivos `.keras`, y vuelve a desplegar tras activarlo.

La interfaz llama a `/api/predict` en el mismo dominio. La configuración
de este despliegue admite fotos de hasta 4 MB. La ejecución local con
frontend y API en puertos separados conserva sus límites. Si la función supera
el límite estándar de tamaño, habilita **Large Functions** con Fluid Compute
y vuelve a desplegar. Comprueba el dominio de producción analizando una foto
de papa y una de otro cultivo.

Referencia: [FastAPI en Vercel](https://vercel.com/docs/frameworks/backend/fastapi)
y [Git LFS en Vercel](https://vercel.com/docs/project-configuration/git-settings#git-large-file-storage-lfs).
