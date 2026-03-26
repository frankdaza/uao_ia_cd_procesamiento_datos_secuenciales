# Proyecto Final: Procesamiento de Datos Secuenciales con Transformers

## 1. Resumen (Abstract)
Este proyecto se centra en la aplicación de la arquitectura Transformer Encoder-Decoder, específicamente el modelo BART (Bidirectional and Auto-Regressive Transformers), para la tarea de resumen automático de textos (summarization). El trabajo demuestra cómo BART combina la comprensión bidireccional de un encoder con la generación autorregresiva de un decoder para resolver tareas de secuencia a secuencia. La implementación utiliza el modelo preentrenado `facebook/bart-large-cnn`, evidenciando su capacidad para extraer y sintetizar información relevante de textos largos, y se proporciona una interfaz interactiva para realizar inferencias en tiempo real.

## 2. Introducción
El procesamiento de datos secuenciales ha sido revolucionado por las arquitecturas basadas en atención. Este proyecto toma como base el artículo **"BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension"** (Lewis et al., 2020). 

- **Repositorio original de BART:** [Fairseq de Facebook Research](https://github.com/facebookresearch/fairseq/tree/main/examples/bart)
- **Contexto del problema:** La sobrecarga de información textual requiere herramientas automáticas capaces de generar resúmenes precisos y coherentes que conserven la información clave.
- **Motivación:** Comprender el funcionamiento interno de los modelos Transformer Encoder-Decoder y su aplicación práctica en tareas de procesamiento de lenguaje natural (NLP).
- **Objetivo:** Implementar el proceso de inferencia del modelo BART para la generación de resúmenes, analizando su arquitectura, el mecanismo de atención y presentando resultados funcionales mediante una interfaz visual interactiva.

## 3. Marco teórico
### Arquitectura Transformer Encoder-Decoder
El modelo Transformer consta de dos componentes principales:
- **Encoder:** Procesa la secuencia de entrada completa de forma bidireccional, capturando el contexto global y las relaciones entre todas las palabras simultáneamente.
- **Decoder:** Genera la secuencia de salida de forma autorregresiva (token a token de izquierda a derecha), condicionada tanto por la salida del Encoder como por los tokens generados previamente.

BART es un *denoising autoencoder* que se preentrena corrompiendo texto con una función de ruido arbitraria y aprendiendo a reconstruir el texto original. Esta innovación le permite sobresalir tanto en tareas de comprensión como de generación.

### Mecanismo de Atención y Tensores Q, K, V
El mecanismo de atención permite al modelo ponderar dinámicamente la importancia de diferentes partes de la entrada al procesar cada token. En la arquitectura Transformer, cada token de entrada se proyecta en tres vectores a través de transformaciones lineales (multiplicando los embeddings por matrices de pesos aprendidas $W_q$, $W_k$, $W_v$):

- **Query (Q):** Representa la "pregunta" que hace un token sobre su relación con otros tokens.
- **Key (K):** Representa la "información clave" que un token ofrece para responder a las queries.
- **Value (V):** Contiene la "información semántica" real del token.

Para calcular la atención, se realiza el producto punto entre Q y K, lo que determina la similitud (qué tanto debe "prestar atención" un token a otro). Estos puntajes se escalan dividiendo por la raíz cuadrada de la dimensión de K ($\sqrt{d_k}$), se pasan por una función softmax para obtener probabilidades (pesos de atención), y finalmente se multiplican por V para obtener la representación final ponderada.

La fórmula de atención escalada es:
$$Attention(Q, K, V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

## 4. Metodología
Para el desarrollo de este proyecto se adoptó un enfoque práctico centrado en la inferencia utilizando pesos preentrenados, evitando el costoso entrenamiento desde cero.
- **Herramientas utilizadas:** Python, Google Colab, librería `transformers` de Hugging Face y PyTorch. Para la interfaz interactiva usamos la librería Gradio.
- **Modelo seleccionado:** Se utilizó `facebook/bart-large-cnn`, una variante de BART afinada específicamente sobre el conjunto de datos CNN/DailyMail, lo que lo hace ideal para tareas de resumen de noticias y textos informativos.
- **Proceso:** El trabajo se divide en la comprensión teórica de los documentos base (BART, BERT, GPT, GPT-2), la implementación del pipeline de inferencia (tokenización, generación, decodificación) y el análisis de los resultados obtenidos.

## 5. Desarrollo e implementación
La implementación principal se encuentra documentada en el notebook `colabs/bart_large_cnn.ipynb` y se complementa con una interfaz interactiva desarrollada en Gradio.

### Pasos para ejecutar el proyecto
1. Instalar las dependencias necesarias (`transformers`, `huggingface_hub`, `gradio`).
2. Configurar el token de acceso de Hugging Face (`HF_TOKEN`) en los secretos de Google Colab.
3. Ejecutar las celdas del notebook para inicializar la interfaz de Gradio.
4. Ingresar el texto a resumir en la interfaz web generada.

### Carga de pesos y preprocesamiento
El proyecto aborda la inferencia desde dos enfoques distintos implementados en el notebook:

#### Enfoque 1: Inferencia Local (Pesos descargados)
Se utiliza la clase `AutoTokenizer` para convertir el texto de entrada en IDs numéricos (tensores) que el modelo puede procesar. Se aplica truncamiento (`truncation=True`) y se define una longitud máxima (`max_length=1024`) para ajustarse a las limitaciones del modelo. Los pesos preentrenados se cargan localmente mediante `AutoModelForSeq2SeqLM`.

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Cargar tokenizador y modelo
model_name = "facebook/bart-large-cnn"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# 2. Preprocesar entrada
texto = "The tower is 324 metres (1,063 ft) tall..."
inputs = tokenizer(texto, return_tensors="pt", max_length=1024, truncation=True)

# 3. Generar salida (Inferencia)
summary_ids = model.generate(inputs["input_ids"], num_beams=4, max_length=50, early_stopping=True)

# 4. Decodificar salida
resumen = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
```

#### Enfoque 2: Inferencia Remota (API de Hugging Face)
Para aligerar la carga computacional local y desplegar la interfaz gráfica de manera eficiente, se implementó un segundo enfoque utilizando `InferenceClient`. Este método delega la carga de pesos y el preprocesamiento a los servidores de Hugging Face.

```python
import os
from huggingface_hub import InferenceClient
from google.colab import userdata

# Configuración del token
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')

# Inicialización del cliente
client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
)

# Inferencia directa
result = client.summarization(
    input_text,
    model="facebook/bart-large-cnn",
)
```

En este segundo enfoque, el preprocesamiento manual (tokenización) es manejado internamente por la API, simplificando el código necesario para la inferencia en la aplicación final de Gradio, la cual también incorpora validaciones de longitud mínima (50 caracteres) y máxima (4096 caracteres) antes de enviar la petición.

## 6. Resultados y análisis
*Nota: Esta sección debe ser completada con los resultados finales de la implementación interactiva.*

### Prueba de Inferencia (Caso Torre Eiffel)
Durante el desarrollo en el notebook, se realizó una prueba de inferencia con un texto descriptivo en inglés sobre la Torre Eiffel.

**Texto Original (743 caracteres):**
> "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930. It was the first structure to reach a height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower in 1957, it is now taller than the Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the Eiffel Tower is the second tallest free-standing structure in France after the Millau Viaduct."

**Resumen Generado (283 caracteres):**
> "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world."

**Análisis Cualitativo:**
- **Tasa de compresión:** El modelo logró reducir el texto a un **38% de su tamaño original** (reducción aproximada del 62%).
- **Coherencia y retención:** El modelo conservó la información más relevante (dimensiones, estructura e hito histórico), omitiendo detalles secundarios como las antenas de transmisión o la comparación con el Millau Viaduct. El resultado es altamente coherente y gramaticalmente correcto.

### Visualizaciones y Capturas de Pantalla
![Interfaz Arquitectura BART en Gradio](/images/BART-Gradio.png)

### Métricas de Desempeño
![Métrica de Tasa de Copmpresión](/images/tasa-compresion.png)

## 7. Conclusiones
- **Aprendizajes:** Se comprendió a profundidad la arquitectura Encoder-Decoder y el rol fundamental del mecanismo de atención y los tensores Q, K, V en la captura de contexto. La integración de componentes preentrenados facilita enormemente el desarrollo de aplicaciones NLP complejas.
- **Limitaciones:** El modelo presenta una restricción inherente en la longitud de entrada (máximo 1024 tokens en inferencia local). Para manejar esto en la interfaz gráfica, se implementó una restricción práctica de 4096 caracteres. Además, al ser un modelo generativo, existe el riesgo de alucinaciones u omisión de detalles secundarios.
Se realizó un fine-tuning del modelo con datasets en idioma inglés del CNN Daily Mail, por lo cual, para obtener los mejores resultados el texto dado debe estar en el idioma inglés y, tener un estilo de redacción muy similar al de noticias como las de CNN.
- **Posibles mejoras:** Implementar un sistema de procesamiento por lotes (chunking) para manejar textos que superen el límite de tokens. Explorar técnicas de cuantización para reducir el uso de memoria y acelerar la inferencia en entornos con recursos limitados.

## 8. Referencias
[1] M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," in *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, Jul. 2020, pp. 7871-7880. [Online]. Available: https://aclanthology.org/2020.acl-main.703/

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proceedings of NAACL-HLT 2019*, 2019, pp. 4171-4186. [Online]. Available: https://arxiv.org/abs/1810.04805

[3] A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, "Improving Language Understanding by Generative Pre-Training," OpenAI, 2018. [Online]. Available: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf

[4] A. Radford et al., "Language Models are Unsupervised Multitask Learners," OpenAI, 2019. [Online]. Available: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

[5] A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30*, 2017. [Online]. Available: https://arxiv.org/abs/1706.03762

[6] Hugging Face, "facebook/bart-large-cnn," Model Card. [Online]. Available: https://huggingface.co/facebook/bart-large-cnn
