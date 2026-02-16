# Guía de Extracción de Embeddings con FinBERT

Este proyecto se encarga de transformar noticias financieras en vectores matemáticos de **768 dimensiones** utilizando el modelo **FinBERT** (Financial BERT).

El objetivo es obtener la "esencia" matemática de cada noticia para ser utilizada posteriormente por otra Inteligencia Artificial, deteniendo el proceso justo antes de que el modelo decida si la noticia es positiva o negativa.

---

## 🧠 Teoría: El Viaje de las Dimensiones

El código implementa el proceso de transformación en 4 pasos clave, explicados a continuación:

### Paso 1: El "Troceado" (Tokenización)
La IA no lee palabras como nosotros, lee números. El primer paso es convertir el texto en identificadores (IDs).
- **Entrada**: "Ventas suben"
- **Proceso**: Se busca en el diccionario de FinBERT (30,522 palabras).
- **Salida**: `[2450, 102]` (IDs numéricos).

### Paso 2: El "Inflado" (Embedding)
Convertimos esos IDs simples en vectores ricos en información.
- **Proceso**: Cada ID busca su "ficha" en la matriz de embeddings del modelo.
- **Salida**: Una lista de **768 números** por cada palabra. Estos números describen propiedades gramaticales y semánticas iniciales.

### Paso 3: El "Cerebro" (12 Capas de Atención)
Aquí ocurre la magia. Las palabras "conversan" entre sí para entender el contexto.
- **Proceso**: A través de 12 capas de redes neuronales, el vector de cada palabra se modifica según sus vecinas. El vector de "suben" aprende que se refiere a "ventas".
- **El Token [CLS]**: Existe un token especial llamado `[CLS]` (Classification) que se coloca al inicio de cada frase. Su única tarea es "escuchar" a todas las demás palabras y resumir la frase entera.
- **Salida**: Al final de la capa 12, el vector del token `[CLS]` contiene el resumen matemático de toda la noticia.

### Paso 4: La Extracción (Lo que hace este código)
Normalmente, FinBERT pasaría este vector a una capa final ("El Aplastado") para reducirlo a 3 números (Positivo, Neutro, Negativo).
- **Nuestra Intervención**: **Detenemos el proceso aquí**. Ignoramos la clasificación de sentimiento.
- **Resultado Final**: Nos quedamos con el vector "puro" de 768 dimensiones del token `[CLS]`.

---

## 💻 El Código: Cómo funciona paso a paso

El script `extract_embeddings.py` realiza este trabajo automáticamente.

### 1. Cargar el Modelo (Líneas 60-70)
```python
model_name = "./finbert_model"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
```
Cargamos **FinBERT** desde la carpeta local. Usamos `AutoModel` (el modelo base) y NO `AutoModelForSequenceClassification`, asegurando que obtenemos los vectores y no la predicción de sentimiento.

### 2. Cargar los Datos (Línea 50)
```python
url = f"hf://datasets/TheFinAI/CLEF_Task3_Trading/{file_path_suffix}"
df = pd.read_parquet(url)
```
Descargamos y leemos el dataset de noticias de **TSLA** (Tesla) y **BTC** (Bitcoin).

### 3. Procesar las Noticias (Función `get_embeddings`)
Esta es la función principal que ejecuta el modelo.

**A. Tokenización (Líneas 23-29):**
```python
encoded_input = tokenizer(batch, padding=True, truncation=True, ...)
```
Prepara el texto para que entre al modelo, agregando el token especial `[CLS]` al inicio.

**B. Inferencia (Línea 33):**
```python
output = model(**encoded_input)
```
Pasa los datos por las 12 capas del "Cerebro".

**C. Extracción del Vector [CLS] (Línea 37):**
```python
cls_embeddings = output.last_hidden_state[:, 0, :]
```
Aquí "rescatamos" el vector que nos interesa:
- `last_hidden_state`: El estado final después de las 12 capas.
- `[:, 0, :]`: Seleccionamos todas las filas (`:`), pero solo la posición `0` (el token `[CLS]`), y conservamos todas sus dimensiones (`:`).

### 4. Guardar Resultado (Líneas 99-102)
```python
df['embedding'] = [e.tolist() for e in embeddings]
df.to_parquet(output_filename)
```
Agregamos una nueva columna `embedding` al archivo original. Ahora cada noticia tiene su vector de 768 números asociado.

---

## 🚀 Cómo Ejecutar

Si ya tienes las dependencias instaladas y la carpeta `finbert_model` descargada:

```bash
python extract_embeddings.py
```

Esto generará dos archivos en tu carpeta:
- `BTC_embeddings.parquet`
- `TSLA_embeddings.parquet`

Cada uno contiene las noticias originales más la columna `embedding` lista para ser usada por tu siguiente Inteligencia Artificial.

---

## 🛠️ Instrucciones de Ejecución Rápida

Si acabas de descargar este código, sigue estos 3 pasos en tu terminal para generar los archivos `.parquet`:

### 1. Instalar Dependencias
Necesitas Python instalado. Ejecuta:
```bash
pip install pandas pyarrow transformers torch huggingface_hub
```

### 2. Ejecutar el Script
El script se encargará de descargar el modelo (FinBERT) y procesar las noticias automáticamente.
```bash
python extract_embeddings.py
```

**Nota**: La primera vez tardará unos minutos descargando el modelo (440MB).
      
### 3. ¡Listo!
Verás aparecer los archivos `TSLA_embeddings.parquet` y `BTC_embeddings.parquet` en esta misma carpeta.
