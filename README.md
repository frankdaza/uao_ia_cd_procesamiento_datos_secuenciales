# Proyecto Final: Procesamiento de Datos Secuenciales con Transformers (BART, BERT, GPT y GPT-2)

## 1. Descripción general del proyecto
Este repositorio reúne documentos base y una implementación práctica para estudiar modelos Transformer aplicados al procesamiento de datos secuenciales. El enfoque teórico se apoya en los trabajos de BART [1], BERT [2], GPT [3] y GPT-2 [4], mientras que la parte experimental se concentra en BART para una tarea de resumen automático de textos.

El objetivo es mostrar cómo evolucionan las arquitecturas Transformer desde modelos bidireccionales de comprensión hasta modelos autorregresivos de generación, y cómo BART combina ambos enfoques para resolver tareas de secuencia a secuencia. La implementación principal usa el modelo `facebook/bart-large-cnn`, afinado para summarization [6].

## 2. Estructura del repositorio
```text
.
├── README.md
├── docs/
│   ├── BART Denoising Sequence to Sequence Pretraining for NLG Translation and Comprehension.pdf.pdf
│   ├── BERT.pdf
│   ├── GPT.pdf
│   └── GPT 2.pdf
└── colabs/
    └── bart-large-cnn.ipynb
```

- `docs/`: artículos base del estudio en formato PDF.
- `colabs/`: notebook con la implementación práctica de BART para resumen de texto.
- `README.md`: portada académica del proyecto, relación conceptual entre modelos y síntesis de resultados.

## 3. Documentos base del estudio
| Documento | Enlace local | Rol en el proyecto |
| --- | --- | --- |
| BART | [BART Denoising Sequence to Sequence Pretraining for NLG Translation and Comprehension.pdf.pdf](docs/BART%20Denoising%20Sequence%20to%20Sequence%20Pretraining%20for%20NLG%20Translation%20and%20Comprehension.pdf.pdf) | Integra un encoder bidireccional y un decoder autorregresivo en una arquitectura seq2seq, y sirve como base del caso práctico del repositorio. |
| BERT | [BERT.pdf](docs/BERT.pdf) | Se usa como antecedente del encoder bidireccional, centrado en comprensión contextual del lenguaje. |
| GPT | [GPT.pdf](docs/GPT.pdf) | Se usa como antecedente del decoder autorregresivo, enfocado en generación de texto de izquierda a derecha. |
| GPT-2 | [GPT 2.pdf](docs/GPT%202.pdf) | Extiende el paradigma generativo y muestra el impacto del escalamiento en modelos de lenguaje no supervisados. |

## 4. Relación conceptual entre BERT, GPT, GPT-2 y BART
Los cuatro documentos permiten recorrer una línea de evolución clara dentro de la familia Transformer:

| Modelo | Tipo de arquitectura | Aporte conceptual |
| --- | --- | --- |
| BERT [2] | Encoder bidireccional | Aprende representaciones profundas del contexto mirando la secuencia completa. |
| GPT [3] | Decoder autorregresivo | Genera texto token a token, condicionado por el historial previo. |
| GPT-2 [4] | Decoder autorregresivo escalado | Demuestra que el aumento de capacidad y datos mejora la generación generalista. |
| BART [1] | Encoder-decoder con denoising | Combina comprensión bidireccional y generación autorregresiva para reconstrucción y generación condicionada. |

En términos prácticos, BART puede entenderse como una arquitectura que toma del encoder de BERT la capacidad de capturar contexto global y del decoder de GPT la capacidad de generar secuencias de salida. Esa combinación lo vuelve especialmente útil para tareas como summarization, traducción y reconstrucción de texto corrupto [1], [5].

## 5. Implementación práctica con BART
La implementación principal del repositorio está en el notebook [colabs/bart-large-cnn.ipynb](colabs/bart-large-cnn.ipynb). Allí se desarrollan dos rutas de inferencia:

1. Inferencia local, descargando tokenizador y pesos del modelo.
2. Inferencia remota, utilizando `InferenceClient` de Hugging Face.

### Herramientas utilizadas
- Python
- Google Colab
- `transformers`
- PyTorch
- Hugging Face Inference Providers

### Modelo utilizado
Se emplea `facebook/bart-large-cnn`, una variante de BART ajustada sobre CNN/DailyMail para tareas de resumen de noticias [6].

### Flujo de trabajo
1. Instalación de dependencias.
2. Carga del tokenizador y del modelo.
3. Tokenización y truncamiento del texto de entrada.
4. Generación del resumen con `beam search`.
5. Decodificación del resultado a texto legible.

### Fragmento base de implementación
```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "facebook/bart-large-cnn"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

inputs = tokenizer(text, return_tensors="pt", max_length=1024, truncation=True)
summary_ids = model.generate(
    inputs["input_ids"],
    num_beams=4,
    max_length=50,
    early_stopping=True,
)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
```

La implementación no añade experimentos separados para BERT, GPT o GPT-2, porque en este repositorio esos modelos cumplen un papel documental y comparativo, no experimental.

## 6. Resultados y análisis
La prueba reportada en el notebook usa un texto descriptivo sobre la Torre Eiffel con 743 caracteres de entrada y un resumen de 283 caracteres de salida.

**Texto original**
> "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building, and the tallest structure in Paris. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world, a title it held for 41 years until the Chrysler Building in New York City was finished in 1930. It was the first structure to reach a height of 300 metres. Due to the addition of a broadcasting aerial at the top of the tower in 1957, it is now taller than the Chrysler Building by 5.2 metres (17 ft). Excluding transmitters, the Eiffel Tower is the second tallest free-standing structure in France after the Millau Viaduct."

**Resumen generado**
> "The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey building. Its base is square, measuring 125 metres (410 ft) on each side. During its construction, the Eiffel Tower surpassed the Washington Monument to become the tallest man-made structure in the world."

### Análisis
- Reducción aproximada de longitud: 62%.
- El modelo conserva la información más relevante sobre dimensiones, estructura e hito histórico.
- El resultado es coherente y gramaticalmente correcto en términos cualitativos.
- No se reportan métricas automáticas como ROUGE en el notebook actual.

### Hallazgos y límites
- BART muestra buen desempeño para resumen abstractivo cuando la entrada se mantiene dentro del límite de 1024 tokens.
- El truncamiento sigue siendo una limitación para documentos largos.
- Como modelo generativo, puede producir salidas imperfectas o resumir con pérdida de detalles secundarios.

## 7. Referencias en formato IEEE
[1] M. Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension," in *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, Jul. 2020, pp. 7871-7880. [Online]. Available: https://aclanthology.org/2020.acl-main.703/

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proceedings of NAACL-HLT 2019*, 2019, pp. 4171-4186. [Online]. Available: https://arxiv.org/abs/1810.04805

[3] A. Radford, K. Narasimhan, T. Salimans, and I. Sutskever, "Improving Language Understanding by Generative Pre-Training," OpenAI, 2018. [Online]. Available: https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf

[4] A. Radford et al., "Language Models are Unsupervised Multitask Learners," OpenAI, 2019. [Online]. Available: https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf

[5] A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems 30*, 2017. [Online]. Available: https://arxiv.org/abs/1706.03762

[6] Hugging Face, "facebook/bart-large-cnn," Model Card. [Online]. Available: https://huggingface.co/facebook/bart-large-cnn
