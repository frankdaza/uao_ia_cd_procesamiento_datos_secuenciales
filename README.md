# Proyecto Final: Procesamiento de Datos Secuenciales con BART

## 1. Resumen (Abstract)
Este proyecto implementa y analiza la arquitectura Transformer **BART** (Bidirectional and Auto-Regressive Transformers) aplicada a la tarea de resumen de textos (Summarization). Se utiliza el modelo preentrenado `facebook/bart-large-cnn` para realizar inferencia tanto de manera local como remota a través de la API de Hugging Face. El trabajo demuestra la capacidad del modelo para comprender secuencias complejas de lenguaje natural y generar resúmenes abstractivos concisos, reduciendo significativamente la longitud del texto original preservando su significado central.

## 2. Introducción
*   **Artículo base**: "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension" (Lewis et al., Facebook AI, 2020).
*   **Enlace al repositorio original**: [fairseq/examples/bart](https://github.com/facebookresearch/fairseq/tree/main/examples/bart)
*   **Contexto del problema**: En la era de la información, la cantidad de texto generado diariamente supera la capacidad humana de lectura. El resumen automático de textos es crucial para extraer rápidamente la información más relevante de documentos extensos.
*   **Motivación y objetivo**: El objetivo es aplicar una arquitectura Transformer Encoder-Decoder de estado del arte (BART) para resolver el problema de la sobrecarga de información mediante resúmenes abstractivos, comprendiendo a profundidad su mecanismo de atención y el proceso de generación de secuencias.

## 3. Marco teórico
### Arquitectura Transformer (Encoder-Decoder)
BART utiliza una arquitectura estándar de traducción automática neuronal basada en secuencias (Sequence-to-Sequence) introducida en "Attention Is All You Need" (Vaswani et al., Google, 2017). Consta de dos partes principales:
1.  **Encoder Bidireccional**: Similar a BERT, lee toda la secuencia de entrada simultáneamente, capturando el contexto tanto a la izquierda como a la derecha de cada palabra.
2.  **Decoder Autorregresivo**: Similar a GPT, genera la secuencia de salida palabra por palabra (de izquierda a derecha), condicionada a la salida del Encoder y a las palabras generadas previamente.

```mermaid
graph LR
    Input["Texto de Entrada"] --> Tokenizer["Tokenización"]
    Tokenizer --> Encoder["Encoder Bidireccional<br>(Procesa contexto global)"]
    Encoder --> Context["Representación del Contexto"]
    Context --> Decoder["Decoder Autorregresivo<br>(Genera token por token)"]
    Decoder --> Output["Texto Generado<br>(Resumen)"]
    Output -.->|"Token previo (Auto-regresión)"| Decoder
```

### Mecanismo de Atención y Tipos de Atención en BART
El núcleo de la arquitectura Transformer es el mecanismo de atención, el cual permite al modelo ponderar la importancia de diferentes palabras al procesar una secuencia. Al ser una arquitectura Encoder-Decoder, BART implementa tres variantes de este mecanismo:

1.  **Self-Attention (Encoder)**: Permite que cada token de la secuencia de entrada preste atención a todos los demás tokens de la *misma* secuencia (contexto bidireccional).
2.  **Masked Self-Attention (Decoder)**: Permite que cada token generado preste atención solo a los tokens generados *anteriormente* en la secuencia de salida, ocultando (enmascarando) los tokens futuros para mantener la propiedad autorregresiva.
3.  **Cross-Attention o Encoder-Decoder Attention (Decoder)**: Es el puente entre ambas partes. Las consultas (*Queries*) provienen de la capa anterior del Decoder, pero las claves (*Keys*) y los valores (*Values*) provienen de la salida final del Encoder. Esto permite que el Decoder "preste atención" a la información relevante del texto original mientras genera el resumen.

#### Generación de Tensores Q, K, V
Para calcular cualquiera de estas atenciones, las representaciones de los tokens se proyectan mediante transformaciones lineales en tres tensores distintos:
*   **Query (Q - Consulta)**: Representa la "pregunta" que hace un token sobre su relación con los demás tokens de la secuencia.
*   **Key (K - Clave)**: Representa la "información clave" que un token ofrece para responder a las consultas (Queries) de otros tokens.
*   **Value (V - Valor)**: Contiene la "información semántica" real o el contenido del token.

**Cálculo de la Atención**:
1.  **Similitud**: Se calcula el producto punto entre las Queries (Q) y las Keys (K) transpuestas ($QK^T$). Esto genera una matriz de puntuaciones que indica qué tanto debe "prestar atención" cada token a todos los demás.
2.  **Escalado y Normalización**: Las puntuaciones se dividen por la raíz cuadrada de la dimensión de las Keys ($\sqrt{d_k}$) para estabilizar los gradientes, y se pasan por una función Softmax para convertirlas en probabilidades (pesos de atención que suman 1).
3.  **Agregación**: Se multiplican los pesos de atención normalizados por los Values (V). El resultado es una representación ponderada donde la información fluye según el patrón de atención.

Fórmula matemática:
$$Attention(Q, K, V) = softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

```mermaid
graph TD
    Input["Embedding de Entrada (X)"] --> Wq["Matriz de Pesos W_q"]
    Input --> Wk["Matriz de Pesos W_k"]
    Input --> Wv["Matriz de Pesos W_v"]
    
    Wq --> Q["Query (Q)"]
    Wk --> K["Key (K)"]
    Wv --> V["Value (V)"]
    
    Q --> Dot["Producto Punto (Q · K^T)"]
    K --> Dot
    
    Dot --> Scale["Escalado ( / √d_k )"]
    Scale --> Softmax["Softmax (Probabilidades)"]
    
    Softmax --> Mult["Multiplicación por V"]
    V --> Mult
    
    Mult --> Out["Salida de Atención"]
```

### Innovaciones de BART
BART es un *denoising autoencoder* (autoencoder eliminador de ruido). Su principal innovación radica en su estrategia de preentrenamiento:
1.  **Corrupción del texto**: Se aplica ruido a la entrada utilizando técnicas novedosas como:
    *   *Text Infilling*: Se reemplazan fragmentos de texto de longitud variable por un único token de máscara (`[MASK]`), obligando al modelo a predecir cuántos tokens faltan.
    *   *Sentence Shuffling*: Se altera aleatoriamente el orden de las oraciones.
2.  **Reconstrucción**: El modelo aprende a reconstruir el texto original sin corromper, optimizando la pérdida de entropía cruzada.

```mermaid
graph LR
    subgraph Pre-entrenamiento de BART
    Orig["Texto Original:<br>A B C D E"] --> Corrupt["Corrupción (Infilling/Shuffling):<br>A [MASK] E C"]
    Corrupt --> Enc["Encoder Bidireccional"]
    Enc --> Dec["Decoder Autorregresivo"]
    Dec --> Recon["Reconstrucción:<br>A B C D E"]
    Recon -.-> Loss["Cálculo de Pérdida<br>(Cross-Entropy)"]
    Orig -.-> Loss
    end
```

Esta generalización permite a BART ser excepcionalmente bueno tanto en tareas de comprensión (gracias al encoder bidireccional) como en tareas de generación (gracias al decoder autorregresivo).

## 4. Metodología
*   **Herramientas utilizadas**: Python, Google Colab, librería `transformers` de Hugging Face, PyTorch.
*   **Pesos preentrenados**: Se utilizó el modelo `facebook/bart-large-cnn`, el cual es la versión grande de BART (400M de parámetros) afinada (fine-tuned) específicamente en el conjunto de datos CNN/DailyMail para la tarea de resumen de noticias.
*   **Proceso**: Se implementaron dos enfoques de inferencia en el notebook `@colabs/bart-large-cnn.ipynb`:
    1.  Inferencia local descargando los pesos del modelo y ejecutándolo en el entorno (GPU/CPU).
    2.  Inferencia remota utilizando la API de Hugging Face (`InferenceClient`).

## 5. Desarrollo e implementación
El proceso de inferencia se divide en los siguientes pasos (ver código en el notebook):

1.  **Instalación y Configuración**: Se instala la librería `transformers` (`!pip install -U transformers`).
2.  **Carga del Modelo y Tokenizador**:
    ```python
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    model_name = "facebook/bart-large-cnn"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    ```
    El tokenizador convierte el texto en números (IDs) que el modelo entiende, y el modelo carga la arquitectura y los pesos preentrenados.
3.  **Preprocesamiento**:
    ```python
    inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
    ```
    El texto de entrada se tokeniza, se convierte a tensores de PyTorch (`pt`), y se trunca a la longitud máxima soportada por BART (1024 tokens).
4.  **Inferencia (Generación)**:
    ```python
    summary_ids = model.generate(inputs["input_ids"], num_beams=4, max_length=50, early_stopping=True)
    ```
    El modelo genera la secuencia de salida. Se utiliza *Beam Search* (`num_beams=4`) para explorar múltiples caminos de generación y encontrar la secuencia más probable. `early_stopping=True` detiene la generación cuando todos los haces (beams) alcanzan el token de fin de secuencia.
5.  **Postprocesamiento**:
    ```python
    tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    ```
    Los IDs generados se decodifican de vuelta a texto legible humano, omitiendo tokens especiales (como padding o fin de secuencia).

## 6. Resultados y análisis

*Nota: [INSERTAR AQUÍ CAPTURAS DE PANTALLA PROPIAS DE LA EJECUCIÓN EN COLAB]*

**Prueba realizada**:
Se ingresó un texto descriptivo sobre la Torre Eiffel de 743 caracteres.

**Texto original (Entrada)**:
> "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930. It was the first structure to reach a height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower in 1957, it is now taller than the Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the Eiffel Tower is the second tallest free-standing structure in France after the Millau Viaduct."

**Resumen generado (Salida)**:
> "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world."

**Análisis**:
*   **Reducción de longitud**: El texto pasó de 743 caracteres a 283 caracteres, logrando una compresión del ~62%.
*   **Calidad de la inferencia**: El modelo logró identificar las oraciones núcleo que describen qué es la torre, sus dimensiones principales y su hito histórico, descartando información secundaria (como la comparación con el Chrysler Building en 1957 o el Viaducto de Millau).
*   **Métricas**: Aunque no se calculó ROUGE explícitamente en este script de inferencia, cualitativamente el resumen es coherente, gramaticalmente correcto y captura la esencia del texto original.

## 7. Conclusiones
*   **Aprendizajes**: La arquitectura Encoder-Decoder es altamente efectiva para tareas de secuencia a secuencia. Comprender el mecanismo de atención (Q, K, V) es fundamental para entender cómo el modelo logra relacionar conceptos distantes en el texto para generar resúmenes coherentes.
*   **Limitaciones**: 
    *   BART tiene un límite estricto de 1024 tokens de entrada. Textos más largos deben ser truncados, lo que implica pérdida de información (como se observó en el warning de PyTorch durante la ejecución).
    *   Los modelos generativos pueden sufrir de "alucinaciones" (inventar datos), aunque en tareas de resumen extractivo/abstractivo con fine-tuning esto se mitiga considerablemente.
*   **Posibles mejoras**: Implementar un mecanismo de *chunking* (dividir el texto en partes, resumir cada parte y luego resumir los resúmenes) para procesar documentos que excedan el límite de 1024 tokens. Además, se podría implementar una interfaz gráfica con Streamlit o Gradio para facilitar la interacción del usuario final.

## 8. Referencias
[1] M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," in *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, Jul. 2020, pp. 7871–7880. [Online]. Available: https://aclanthology.org/2020.acl-main.703/

[2] A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30*, 2017. [Online]. Available: https://arxiv.org/abs/1706.03762

[3] Hugging Face, "Attention mechanisms," Hugging Face Documentation. [Online]. Available: https://huggingface.co/docs/transformers/main/en/attention

[4] Hugging Face, "facebook/bart-large-cnn," Model Card. [Online]. Available: https://huggingface.co/facebook/bart-large-cnn
