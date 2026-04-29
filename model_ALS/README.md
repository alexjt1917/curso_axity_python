# Proyecto ALS con PySpark

Este proyecto contiene un flujo de recomendación usando **PySpark** y el algoritmo **ALS** para construir recomendaciones a partir de datos de interacciones usuario-producto.

El proyecto está preparado para ejecutarse localmente en VS Code usando Poetry y notebooks de Jupyter.

---

## 1. Requisitos previos

Antes de ejecutar el proyecto, instala:

- Python 3.10 o 3.11
- Java JDK 17
- Poetry
- VS Code
- Extensión de Python y Jupyter para VS Code

Verifica que Java esté instalado:

```bash
java -version
```

Verifica que Poetry esté instalado:

```bash
poetry --version
```

---

## 2. Clonar el repositorio

```bash
git clone URL_DEL_REPOSITORIO
cd curso_axity_python/model_ALS
```

---

## 3. Instalar dependencias

Este proyecto usa Poetry para manejar las librerías.

Primero instala todas las dependencias:

```bash
poetry install
```

Si el entorno virtual no se crea dentro del proyecto, puedes configurar Poetry así:

```bash
poetry config virtualenvs.in-project true
poetry install
```

---

## 4. Registrar el kernel para notebooks

Ejecuta:

```bash
poetry run python -m ipykernel install --user --name model-als --display-name "Python (model-als)"
```

Después, en VS Code:

```text
Select Kernel > Python (model-als)
```

---

## 5. Verificar instalación de PySpark

Ejecuta:

```bash
poetry run python -c "import pyspark; print(pyspark.__version__)"
```

También puedes probar Spark con:

```bash
poetry run python -c "from pyspark.sql import SparkSession; spark = SparkSession.builder.appName('test').master('local[*]').getOrCreate(); print(spark.version); spark.stop()"
```

Si aparece la versión de Spark, el ambiente está listo.

---

## 6. Estructura del proyecto

```text
model_ALS/
│
├── src/
│   ├── ModelPredictions.py
│   ├── PreProcess.py
│   ├── RecommendationModel.py
│   └── StaticModel.py
│
├── notebooks/
│   ├── overfitting_analysis.ipynb
│   ├── overfitting_analysis_pinturas.ipynb
│   ├── retraining_model.ipynb
│   └── retraining_model_paintings.ipynb
│
├── data/
│   └── aquí deben colocarse los datos de entrada
│
├── models/
│   └── aquí se guardan modelos o factores ALS entrenados
│
├── pyproject.toml
├── poetry.lock
├── README.md
└── .gitignore
```

---

## 7. Orden recomendado de ejecución

Ejecuta los archivos en este orden:

### Paso 1: Preparar datos

Primero coloca los archivos de entrada en la carpeta:

```text
data/
```

Por ejemplo:

```text
data/ratings.parquet
data/items.parquet
data/users.parquet
```

Si los datos son muy pesados, no deben subirse al repositorio. En ese caso, deben descargarse manualmente o desde una fuente externa.

---

### Paso 2: Ejecutar preprocesamiento

Ejecuta el script o notebook encargado de limpiar y transformar los datos.

Ejemplo:

```bash
poetry run python src/PreProcess.py
```

Este paso debe generar las tablas o archivos limpios necesarios para entrenar el modelo.

---

### Paso 3: Entrenar modelo ALS

Ejecuta el script o notebook de entrenamiento:

```bash
poetry run python src/RecommendationModel.py
```

Este paso debería generar los factores del modelo o un modelo ALS guardado en la carpeta:

```text
models/
```

---

### Paso 4: Generar recomendaciones

Ejecuta:

```bash
poetry run python src/ModelPredictions.py
```

Este paso carga el modelo o los factores ALS y genera recomendaciones para usuarios o productos.

---

### Paso 5: Analizar overfitting

Abre alguno de los notebooks:

```text
notebooks/overfitting_analysis.ipynb
notebooks/overfitting_analysis_pinturas.ipynb
```

Selecciona el kernel:

```text
Python (model-als)
```

y ejecuta las celdas en orden.

---

## 8. Uso en notebooks

No instales librerías desde los notebooks usando:

```python
!pip install pyspark
```

Las dependencias ya están definidas en `pyproject.toml`.

En su lugar, asegúrate de seleccionar el kernel correcto:

```text
Python (model-als)
```

---

## 9. Notas sobre Google Colab

Si un notebook contiene código como:

```python
from google.colab import drive
drive.mount("/content/drive")
```

ese código solo funciona en Google Colab.

Para ejecutarlo localmente en VS Code, usa rutas locales como:

```python
DATA_PATH = "data/"
MODEL_PATH = "models/"
```

---

## 10. Comandos útiles

Ejecutar tests:

```bash
poetry run pytest
```

Formatear código:

```bash
poetry run black .
poetry run isort .
```

Revisar estilo:

```bash
poetry run ruff check .
```

Corregir errores simples automáticamente:

```bash
poetry run ruff check . --fix
```

---

## 11. Actualizar dependencias

Si agregas una nueva librería, usa:

```bash
poetry add nombre_libreria
```

Por ejemplo:

```bash
poetry add seaborn
```

Para librerías solo de desarrollo:

```bash
poetry add --group dev pytest black isort ruff
```

---

## 12. Resumen rápido para ejecutar el proyecto

```bash
git clone URL_DEL_REPOSITORIO
cd curso_axity_python/model_ALS
poetry install
poetry run python -m ipykernel install --user --name model-als --display-name "Python (model-als)"
poetry run python -c "import pyspark; print(pyspark.__version__)"
```

Después abre los notebooks en VS Code y selecciona:

```text
Python (model-als)
```
