---
name: transformer-inference
description: Enseña al agente cómo estructurar y explicar la inferencia de modelos Transformer Encoder-Decoder (como BART), haciendo énfasis en la generación de tensores Q, K, V, y el mecanismo de atención. Úsalo cuando se hable de Transformers, BART, mecanismo de atención, o inferencia de modelos de lenguaje.
---

# Inferencia de Modelos Transformer (Encoder-Decoder)

## Instrucciones

Cuando debas explicar o implementar la inferencia de un modelo Transformer (especialmente Encoder-Decoder como BART), sigue estas pautas:

1. **Explicación de la Arquitectura**:
   - Describe claramente que el modelo consta de un **Encoder** (que procesa la secuencia de entrada) y un **Decoder** (que genera la secuencia de salida de forma autorregresiva).
   - Menciona que BART es un *denoising autoencoder* preentrenado corrompiendo texto y aprendiendo a reconstruirlo.

2. **Mecanismo de Atención y Tensores Q, K, V**:
   - Explica que el mecanismo de atención permite al modelo ponderar la importancia de diferentes partes de la entrada.
   - Define los tensores:
     - **Query (Q)**: Representa la "pregunta" que hace un token sobre su relación con otros.
     - **Key (K)**: Representa la "información clave" que un token ofrece para responder a las queries.
     - **Value (V)**: Contiene la "información semántica" real del token.
   - Explica la fórmula de atención escalada: `Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V`.
   - Menciona que estos tensores se generan multiplicando los embeddings de entrada por matrices de pesos aprendidas (`W_q`, `W_k`, `W_v`).

3. **Proceso de Inferencia**:
   - **Preprocesamiento**: Tokenización del texto de entrada usando `AutoTokenizer`.
   - **Generación**: Uso del método `generate` del modelo (`AutoModelForSeq2SeqLM`), explicando parámetros como `max_length`, `num_beams` (para beam search), y `early_stopping`.
   - **Postprocesamiento**: Decodificación de los IDs generados a texto legible usando `tokenizer.decode`.

## Ejemplos

### Explicación del Mecanismo de Atención
"En la arquitectura Transformer, cada token de entrada se proyecta en tres vectores: Query (Q), Key (K) y Value (V), a través de transformaciones lineales. Para calcular la atención, se realiza el producto punto entre Q y K, determinando la similitud (qué tanto debe 'prestar atención' un token a otro). Estos puntajes se escalan dividiendo por la raíz cuadrada de la dimensión de K, se pasan por una función softmax para obtener probabilidades, y finalmente se multiplican por V para obtener la representación final ponderada."

### Código de Inferencia Básico
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1. Cargar tokenizador y modelo
tokenizer = AutoTokenizer.from_pretrained("facebook/bart-large-cnn")
model = AutoModelForSeq2SeqLM.from_pretrained("facebook/bart-large-cnn")

# 2. Preprocesar entrada
texto = "El texto largo a resumir..."
inputs = tokenizer(texto, return_tensors="pt", max_length=1024, truncation=True)

# 3. Generar salida (Inferencia)
summary_ids = model.generate(inputs["input_ids"], num_beams=4, max_length=150, early_stopping=True)

# 4. Decodificar salida
resumen = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(resumen)
```
