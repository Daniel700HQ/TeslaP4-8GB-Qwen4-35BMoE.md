# Qwen4-35B-A3B (UD-Q3_K_XL) | Tesla P4 8GB VRAM | Xeon 2 core 2 Threads | 32GB RAM

Documentación técnica de despliegue híbrido GPU/CPU+RAM en Windows (`llama.cpp` build `b13048`, CUDA 12.4) para inferencia multimodal de contexto largo (`100k`) con razonamiento extendido (`xhigh`) y decodificación especulativa (`draft-mtp`).

NOTA IMPORTANTE : Debido a que estaba apurado decidi interrumpir la evaluacion pero esto ya fue repetido anteriormente, solo que al momento de hacer la documentacion decidi interrumpir la evaluacion. La evaluacion real snteriormente tomo 23 minutos en generar 20 mil token
---

## 1. Hardware, Telemetría y Consumo de Recursos

* **GPU:** `NVIDIA Tesla P4` (Arquitectura Pascal `sm_61`, modo `TCC`, Driver `582.99`, CUDA `13.0`)
  * **Uso:** `84%`
  * **Potencia / Estado / Temperatura:** `46W / 75W` (`P0`, `78°C`)
  * **VRAM consumida vs total:** `7585 MiB / 7680 MiB` (`7544 MiB` del proceso `llama-server.exe`, `7484 MiB` libres previos al arranque, `95 MiB` libres totales en ejecución)
* **CPU:** `Intel(R) Xeon(R) CPU @ 2.30GHz` (`2 cores / 2 threads`, AVX2 / FMA / F16C / BMI2)
  * **Uso:** `100%` sostenido durante inferencia (coordinación MoE por capa con `splits = 42`, búsquedas en tabla `per_layer_token_embd` y carga del sistema en 2 vCPUs)
* **RAM consumida vs total:** `~20 GB / 32 GB` (`33788 MiB` totales detectados, `30834 MiB` libres previos al arranque)
* **Sistema operativo:** `Microsoft Windows 10.0.26100.34029` (Windows Server / 11 x64)

---

## 2. Arquitectura del Modelo y Asignación de Memoria

Modelo `Qwen4-35B-A3B` (`qwen4exp`, `56.38 B` de parámetros totales incluyendo embeddings por capa, `28.75 GiB` / `4.38 BPW` en GGUF, `n_ctx_train = 1,048,576`, `n_vocab = 248,320`): 40 capas híbridas (`30` recurrentes Gated DeltaNet/SSM + `10` de atención completa con intervalo `4`), `256` expertos (`8` activos/token) y `1` capa predictiva MTP (`nextn_predict_layers = 1`).

### Distribución en VRAM (`7,135 MiB` estáticos + runtime CUDA ≈ `7,544 MiB`)
* **Pesos densos, atención, SSM y salida (`42/42` capas):** `2,356.57 MiB`
* **Caché KV principal (`100096` celdas, `q8_0`):** `1,038.59 MiB` (`K: 519.30 MiB`, `V: 519.30 MiB`) + `2.66 MiB` rotación
* **Caché Indexer principal (`100096` celdas, `q8_0`):** `259.65 MiB` + `2.50 MiB` rotación
* **Estados recurrentes RS (`40` capas, `2 rs_seq replay`, `f32`):** `68.13 MiB`
* **Caché MoE dinámico (`--moe-cache-mib 1240`):** `1,237.67 MiB` (`19–20` slots por capa ≈ `7.8%` de expertos / `~2.5` tokens; `0%` misses ejecutados en CPU)
* **Buffer de cómputo principal:** `514.24 MiB`
* **Contexto Draft MTP (`f16`):** `545.82 MiB` totales (`195.50 MiB` KV + `48.88 MiB` Indexer + `64.03 MiB` `h_nextn` + `237.41 MiB` cómputo)
* **Codificador visual (`mmproj-BF16.gguf`, `qwen3vl_merger`, `27` capas):** `1,109.08 MiB` totales (`860.98 MiB` pesos + `248.10 MiB` cómputo)

### Distribución en RAM y Disco
* **Expertos MoE en memoria fija (`CUDA_Host`, `--load-mode none --cpu-moe`):** `16,096.81 MiB` (`~15.72 GiB`) para DMA directo por PCIe hacia la GPU.
* **Tabla `per_layer_token_embd.weight` (`CPU_Mapped`, `--lazy-mode on`):** `10,986.57 MiB` (`~10.73 GiB`) leídos bajo demanda desde disco con *prefetch* y cacheados dinámicamente en páginas activas de Windows.
* **Buffers host y caché de prompts (`--cache-ram 1024`):** `~93 MiB` buffers de cómputo/salida + hasta `1024 MiB` de prompts y checkpoints (`68.16 MiB` c/u).

---

## 3. Resultados del Benchmark Real (Multimodal + Reasoning `xhigh`)

* **Carga evaluada:** `33,545 tokens` de entrada (`405` de texto + `16` imágenes escaladas a `~2,048` tokens c/u con `--image-min-tokens 2100`).
* **Tiempo y velocidad de prefill:** `5m 47s` (`347.40 s`) → **`96.55 t/s`** en log (`96.49 tk/s` en interfaz; `~8.7–14.2 s` por imagen).
* **Generación completa:** **`4,264 tokens`** en `4m 45s` → **`14.94 tk/s`** en interfaz (`15.27 t/s` promedio en log hasta el token `3,571`).
* **Tiempo total de la petición:** `10m 46s`.
* **Especulación MTP (`n_max=2`, `p_min=0.4`):** aceptación media de `~1.92` tokens/paso (`~46%` en pruebas base; evita verificar segundos tokens de baja confianza).

---

## 4. Claves Técnicas de la Configuración

* **Prevención de OOM en 8 GB:** Mantener `--cache-type-k-draft f16` y `--cache-type-v-draft f16` es obligatorio en esta GPU; usar `q8_0` en el *draft* activa rotación Hadamard y eleva su buffer de cómputo de `237.41 MiB` a `440.91 MiB` (`+89.5 MiB` netos extra), provocando `CUDA error: out of memory`. `--fit off` evita que el autoajustador recorte los `100,000` tokens de contexto.
* **Control de CPU en Dual-Core:** `set GGML_CUDA_BLOCKING_SYNC=1`, `--threads 2`, `--poll 0` y `--poll-batch 0` eliminan la espera activa (*spin-wait*) en sincronizaciones de CUDA y del pool de hilos.
* **Control de razonamiento infinito:** `--chat-template-kwargs` fija `reasoning_effort` en `xhigh` (la plantilla Jinja de Qwen4 acepta `xhigh`, `high`, `low` y `off`, rechazando `medium`), mientras `--reasoning-budget 16384` y `--reasoning-budget-message` evitan bucles interminables de `<think>`.
* **Muestreo recomendado:** `temperature 1.0`, `top_p 0.95`, `top_k 20`, `min_p 0.0`, `presence_penalty 0.0`, `repeat_penalty 1.0`, alineados con los metadatos GGUF del modelo.
* **Resolución visual:** `--image-min-tokens 2100` fuerza detalle alto (`image_min_pixels = 2,150,400`, tope por defecto `2116` tokens) para OCR fino dentro de capturas y documentos.

---

## 5. Script de Ejecución

```bat
@echo off
setlocal

cd /d "%USERPROFILE%\Downloads"

set "MODEL=Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"
set "MMPROJ=mmproj-BF16.gguf"

REM Evita que CUDA queme el 100% de tus 2 cores esperando sincronizacion
set GGML_CUDA_BLOCKING_SYNC=1

"%USERPROFILE%\Downloads\llama-b13048-bin-win-cuda-12.4-x64\llama-server.exe" ^
  --model "%MODEL%" ^
  --mmproj "%MMPROJ%" ^
  --n-gpu-layers all ^
  --cpu-moe ^
  --moe-cache-mib 1240 ^
  --fit off ^
  --threads 2 ^
  --poll 0 ^
  --poll-batch 0 ^
  --override-tensor per_layer_token_embd=CPU ^
  --load-mode none ^
  --lazy-mode on ^
  --cache-ram 1024 ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --spec-draft-p-min 0.4 ^
  --cache-type-k-draft f16 ^
  --cache-type-v-draft f16 ^
  --ctx-size 100000 ^
  --cache-type-k q8_0 ^
  --cache-type-v q8_0 ^
  --parallel 1 ^
  --chat-template-kwargs "{\"reasoning_effort\":\"xhigh\"}" ^
  --reasoning-budget 16384 ^
  --reasoning-budget-message " He pensado suficiente, paso a la respuesta final." ^
  --temperature 1.0 ^
  --top-p 0.95 ^
  --top-k 20 ^
  --min-p 0.0 ^
  --presence-penalty 0.0 ^
  --repeat-penalty 1.0 ^
  --port 8080 ^
  --alias Qwen4-35B-A3B ^
  --log-verbosity 4 ^
  --image-min-tokens 2100

pause
endlocal
```

---

## 6. Repositorio y Archivos del Modelo

* **Repositorio Unsloth:** https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main
* **Modelo (Parte 1 de 2, 19.4 GB):** https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
* **Modelo (Parte 2 de 2, 11.2 GB):** https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf
* **Proyector Multimodal BF16 (903 MB):** https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-BF16.gguf














``` text

Microsoft Windows [Version 10.0.26100.34029]
(c) Microsoft Corporation. All rights reserved.

C:\Users\Administrator>nvidia-smi
Sun Dec 13 23:22:51 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 582.99                 Driver Version: 582.99         CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla P4                     TCC   |   00000000:00:04.0 Off |                    0 |
| N/A   78C    P0             46W /   75W |    7585MiB /   7680MiB |     84%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            5016      C   ...uda-12.4-x64\llama-server.exe       7544MiB |
+----------------------------



0.00.487.684 I srv  llama_server: initializing ...
0.00.487.738 I cmn  common_param: common_params_print_info: build 13048 (64655fba1) with Clang 22.1.8 for Windows x86_64
0.00.487.739 I cmn  common_param: common_params_print_info: verbosity = 4 (adjust with the `-lv N` CLI arg)
0.00.487.744 I cmn  common_param: device_info:
0.00.586.174 I cmn  common_param:   - CUDA0   : Tesla P4 (7599 MiB, 7484 MiB free)
0.00.586.220 I cmn  common_param:   - CPU     : Intel(R) Xeon(R) CPU @ 2.30GHz (33788 MiB, 30834 MiB free)
0.00.586.348 I cmn  common_param: system_info: n_threads = 2 (n_threads_batch = 2) / 2 | CUDA : ARCHS = 500,610,700,750,800,860,890,900 | USE_GRAPHS = 1 | FA_QUANTS = q4_0-q4_0,q8_0-q8_0,f16-f16,bf16-bf16,f8_e4m3-f8_e4m3 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 |
0.00.586.535 I srv  init_listene: running without SSL
0.00.589.227 I srv          init: using 5 threads for HTTP server
0.00.589.600 W srv  server_setup: security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)
0.00.600.616 I mtmd_model_loader: model name:   Qwen4-35B-A3B
0.00.600.626 I mtmd_model_loader: description:
0.00.600.631 I mtmd_model_loader: GGUF version: 3
0.00.600.636 I mtmd_model_loader: alignment:    32
0.00.600.637 I mtmd_model_loader: n_tensors:    334
0.00.600.637 I mtmd_model_loader: n_kv:         28
0.00.600.638 I
0.00.600.642 I mtmd_model_loader: has vision encoder
0.00.600.697 I srv    load_model: loading model 'Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf'
0.00.600.698 I srv    load_model: local path 'Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf'
0.00.806.587 I llama_model_loader: additional 1 GGUFs metadata loaded.
0.00.806.624 I llama_model_loader: loaded meta data with 70 key-value pairs and 912 tensors from Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf (version GGUF V3 (latest))
0.00.806.713 I llama_model_loader: Dumping metadata keys/values. Note: KV overrides do not apply in this output.
0.00.806.731 I llama_model_loader: - kv   0:                       general.architecture str              = qwen4exp
0.00.806.733 I llama_model_loader: - kv   1:                               general.type str              = model
0.00.806.745 I llama_model_loader: - kv   2:                     general.sampling.top_k i32              = 20
0.00.806.753 I llama_model_loader: - kv   3:                     general.sampling.top_p f32              = 0.950000
0.00.806.755 I llama_model_loader: - kv   4:                      general.sampling.temp f32              = 1.000000
0.00.806.757 I llama_model_loader: - kv   5:                               general.name str              = Qwen4-35B-A3B
0.00.806.758 I llama_model_loader: - kv   6:                         general.size_label str              = 256x23B
0.00.806.759 I llama_model_loader: - kv   7:                            general.license str              = apache-2.0
0.00.806.761 I llama_model_loader: - kv   8:                       general.quantized_by str              = Unsloth
0.00.806.763 I llama_model_loader: - kv   9:                           general.repo_url str              = https://huggingface.co/unsloth
0.00.806.767 I llama_model_loader: - kv  10:                               general.tags arr[str,1]       = ["unsloth"]
0.00.806.773 I llama_model_loader: - kv  11:                       qwen4exp.block_count u32              = 41
0.00.806.774 I llama_model_loader: - kv  12:                    qwen4exp.context_length u32              = 1048576
0.00.806.776 I llama_model_loader: - kv  13:                  qwen4exp.embedding_length u32              = 2048
0.00.806.777 I llama_model_loader: - kv  14:              qwen4exp.attention.head_count u32              = 16
0.00.806.778 I llama_model_loader: - kv  15:           qwen4exp.attention.head_count_kv u32              = 2
0.00.806.781 I llama_model_loader: - kv  16:           qwen4exp.rope.dimension_sections arr[i32,4]       = [11, 11, 10, 0]
0.00.806.784 I llama_model_loader: - kv  17:                    qwen4exp.rope.freq_base f32              = 10000000.000000
0.00.806.787 I llama_model_loader: - kv  18:  qwen4exp.attention.layer_norm_rms_epsilon f32              = 0.000001
0.00.806.788 I llama_model_loader: - kv  19:                      qwen4exp.expert_count u32              = 256
0.00.806.789 I llama_model_loader: - kv  20:                 qwen4exp.expert_used_count u32              = 8
0.00.806.790 I llama_model_loader: - kv  21:              qwen4exp.attention.key_length u32              = 256
0.00.806.792 I llama_model_loader: - kv  22:            qwen4exp.attention.value_length u32              = 256
0.00.806.793 I llama_model_loader: - kv  23:        qwen4exp.expert_feed_forward_length u32              = 512
0.00.806.794 I llama_model_loader: - kv  24: qwen4exp.expert_shared_feed_forward_length u32              = 512
0.00.806.796 I llama_model_loader: - kv  25:              qwen4exp.nextn_predict_layers u32              = 1
0.00.806.797 I llama_model_loader: - kv  26:                   qwen4exp.ssm.conv_kernel u32              = 4
0.00.806.798 I llama_model_loader: - kv  27:                    qwen4exp.ssm.state_size u32              = 128
0.00.806.799 I llama_model_loader: - kv  28:                   qwen4exp.ssm.group_count u32              = 16
0.00.806.800 I llama_model_loader: - kv  29:                qwen4exp.ssm.time_step_rank u32              = 32
0.00.806.802 I llama_model_loader: - kv  30:                    qwen4exp.ssm.inner_size u32              = 4096
0.00.806.814 I llama_model_loader: - kv  31:        qwen4exp.attention.recurrent_layers arr[bool,41]     = [true, true, true, false, true, true,...
0.00.806.816 I llama_model_loader: - kv  32:           qwen4exp.full_attention_interval u32              = 4
0.00.806.817 I llama_model_loader: - kv  33:              qwen4exp.rope.dimension_count u32              = 64
0.00.806.818 I llama_model_loader: - kv  34:            qwen4exp.hyper_connection.count u32              = 4
0.00.806.819 I llama_model_loader: - kv  35:         qwen4exp.hyper_connection.low_rank u32              = 256
0.00.806.820 I llama_model_loader: - kv  36:      qwen4exp.attention.indexer.head_count u32              = 4
0.00.806.821 I llama_model_loader: - kv  37:      qwen4exp.attention.indexer.key_length u32              = 128
0.00.806.822 I llama_model_loader: - kv  38:           qwen4exp.attention.indexer.top_k u32              = 2048
0.00.806.828 I llama_model_loader: - kv  39:         qwen4exp.attention.compress_ratios arr[i32,41]      = [0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, ...
0.00.806.830 I llama_model_loader: - kv  40:                        qwen4exp.ple.layers arr[i32,1]       = [1]
0.00.806.832 I llama_model_loader: - kv  41:                    qwen4exp.ple.ngram_size u32              = 3
0.00.806.833 I llama_model_loader: - kv  42:               qwen4exp.ple.heads_per_ngram u32              = 8
0.00.806.834 I llama_model_loader: - kv  43:                   qwen4exp.ple.conv_kernel u32              = 4
0.00.806.835 I llama_model_loader: - kv  44:                  qwen4exp.ple.eos_token_id u32              = 248044
0.00.806.837 I llama_model_loader: - kv  45:                qwen4exp.ple.image_token_id u32              = 248056
0.00.806.838 I llama_model_loader: - kv  46:  qwen4exp.embedding_length_per_layer_input u32              = 128
0.00.806.847 I llama_model_loader: - kv  47:             qwen4exp.ple.layer_multipliers arr[u64,3]       = [23703573157769, 20109073645365, 8052...
0.00.806.851 I llama_model_loader: - kv  48:                  qwen4exp.ple.head_offsets arr[u64,16]      = [0, 10000019, 20000098, 30000201, 400...
0.00.806.855 I llama_model_loader: - kv  49:              qwen4exp.ple.head_vocab_sizes arr[u64,16]      = [10000019, 10000079, 10000103, 100001...
0.00.806.857 I llama_model_loader: - kv  50:                       tokenizer.ggml.model str              = gpt2
0.00.806.858 I llama_model_loader: - kv  51:                         tokenizer.ggml.pre str              = qwen4
0.00.806.863 I llama_model_loader: - kv  52:                      tokenizer.ggml.tokens arr[str,248320]  = ["!", "\"", "#", "$", "%", "&", "'", ...
0.00.806.867 I llama_model_loader: - kv  53:                  tokenizer.ggml.token_type arr[i32,248320]  = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...
0.00.806.872 I llama_model_loader: - kv  54:                      tokenizer.ggml.merges arr[str,247587]  = ["Ġ Ġ", "ĠĠ ĠĠ", "i n", "Ġ t",...
0.00.806.873 I llama_model_loader: - kv  55:                tokenizer.ggml.eos_token_id u32              = 248046
0.00.806.874 I llama_model_loader: - kv  56:            tokenizer.ggml.padding_token_id u32              = 248044
0.00.806.876 I llama_model_loader: - kv  57:               tokenizer.ggml.add_bos_token bool             = false
0.00.806.877 I llama_model_loader: - kv  58:               tokenizer.ggml.add_eos_token bool             = false
0.00.806.903 I llama_model_loader: - kv  59:                    tokenizer.chat_template str              = {#- Qwen4 Jinja chat template for com...
0.00.806.905 I llama_model_loader: - kv  60:                tokenizer.ggml.clean_spaces bool             = false
0.00.807.303 I llama_model_loader: - kv  61:               general.quantization_version u32              = 2
0.00.807.310 I llama_model_loader: - kv  62:                          general.file_type u32              = 12
0.00.807.315 I llama_model_loader: - kv  63:                      quantize.imatrix.file str              = Qwen4-35B-A3B-GGUF/imatrix_unsloth.gguf
0.00.807.318 I llama_model_loader: - kv  64:                   quantize.imatrix.dataset str              = unsloth_calibration_Qwen4-35B-A3B.txt
0.00.807.320 I llama_model_loader: - kv  65:             quantize.imatrix.entries_count u32              = 632
0.00.807.322 I llama_model_loader: - kv  66:              quantize.imatrix.chunks_count u32              = 93
0.00.807.324 I llama_model_loader: - kv  67:                                   split.no u16              = 0
0.00.807.326 I llama_model_loader: - kv  68:                        split.tensors.count i32              = 912
0.00.807.327 I llama_model_loader: - kv  69:                                split.count u16              = 2
0.00.807.336 I llama_model_loader: - type  f32:  335 tensors
0.00.807.337 I llama_model_loader: - type  f16:    1 tensors
0.00.807.339 I llama_model_loader: - type q8_0:  412 tensors
0.00.807.340 I llama_model_loader: - type q4_K:   57 tensors
0.00.807.341 I llama_model_loader: - type q6_K:    1 tensors
0.00.807.343 I llama_model_loader: - type iq4_nl:    2 tensors
0.00.807.344 I llama_model_loader: - type iq3_s:   48 tensors
0.00.807.345 I llama_model_loader: - type iq4_xs:   32 tensors
0.00.807.346 I llama_model_loader: - type bf16:   24 tensors
0.00.807.352 I print_info: file format = GGUF V3 (latest)
0.00.807.353 I print_info: file type   = Q3_K - Medium
0.00.807.361 I print_info: file size   = 28.75 GiB (4.38 BPW)
0.00.807.779 I llama_prepare_model_devices: using device CUDA0 (Tesla P4) (0000:00:04.0) - 7484 MiB free
0.01.081.365 I load: 0 unused tokens
0.01.166.299 I load: printing all EOG tokens:
0.01.166.333 I load:   - 248044 ('<|endoftext|>')
0.01.166.334 I load:   - 248046 ('<|im_end|>')
0.01.166.335 I load:   - 248063 ('<|fim_pad|>')
0.01.166.336 I load:   - 248064 ('<|repo_name|>')
0.01.166.336 I load:   - 248065 ('<|file_sep|>')
0.01.167.903 I load: special tokens cache size = 33
0.01.238.924 I load: token to piece cache size = 1.7581 MB
0.01.238.980 I print_info: arch                  = qwen4exp
0.01.238.981 I print_info: vocab_only            = 0
0.01.238.982 I print_info: no_alloc              = 0
0.01.238.983 I print_info: n_ctx_train           = 1048576
0.01.238.985 I print_info: n_embd_inp            = 2048
0.01.238.986 I print_info: n_embd                = 2048
0.01.238.987 I print_info: n_embd_out            = 8192
0.01.238.988 I print_info: n_layer               = 40
0.01.238.988 I print_info: n_layer_all           = 41
0.01.239.034 I print_info: n_head                = 16
0.01.239.038 I print_info: n_head_kv             = 2
0.01.239.039 I print_info: n_rot                 = 64
0.01.239.041 I print_info: n_swa                 = 0
0.01.239.042 I print_info: is_swa_any            = 0
0.01.239.043 I print_info: non_causal_type       = 0
0.01.239.043 I print_info: n_embd_head_k         = 256
0.01.239.044 I print_info: n_embd_head_v         = 256
0.01.239.048 I print_info: n_gqa                 = 8
0.01.239.052 I print_info: n_embd_k_gqa          = 512
0.01.239.056 I print_info: n_embd_v_gqa          = 512
0.01.239.076 I print_info: f_norm_eps            = 0.0e+00
0.01.239.079 I print_info: f_norm_rms_eps        = 1.0e-06
0.01.239.080 I print_info: f_clamp_kqv           = 0.0e+00
0.01.239.080 I print_info: f_max_alibi_bias      = 0.0e+00
0.01.239.081 I print_info: f_logit_scale         = 0.0e+00
0.01.239.082 I print_info: f_attn_scale          = 0.0e+00
0.01.239.088 I print_info: f_attn_value_scale    = 0.0000
0.01.239.097 I print_info: n_ff                  = 0
0.01.239.098 I print_info: n_expert              = 256
0.01.239.098 I print_info: n_expert_used         = 8
0.01.239.099 I print_info: n_expert_groups       = 0
0.01.239.100 I print_info: n_group_used          = 0
0.01.239.101 I print_info: causal attn           = 1
0.01.239.102 I print_info: pooling type          = -1
0.01.239.102 I print_info: rope type             = 40
0.01.239.104 I print_info: rope scaling          = linear
0.01.239.130 I print_info: freq_base_train       = 10000000.0
0.01.239.133 I print_info: freq_scale_train      = 1
0.01.239.134 I print_info: n_ctx_orig_yarn       = 1048576
0.01.239.135 I print_info: rope_yarn_log_mul     = 0.0000
0.01.239.136 I print_info: rope_finetuned        = unknown
0.01.239.137 I print_info: mrope sections        = [11, 11, 10, 0]
0.01.239.139 I print_info: model type            = 35B.A3B
0.01.239.141 I print_info: model params          = 56.38 B
0.01.239.142 I print_info: general.name          = Qwen4-35B-A3B
0.01.239.144 I print_info: vocab type            = BPE
0.01.239.145 I print_info: n_vocab               = 248320
0.01.239.145 I print_info: n_merges              = 247587
0.01.239.147 I print_info: BOS token             = 11 ','
0.01.239.148 I print_info: EOS token             = 248046 '<|im_end|>'
0.01.239.149 I print_info: EOT token             = 248046 '<|im_end|>'
0.01.239.150 I print_info: PAD token             = 248044 '<|endoftext|>'
0.01.239.151 I print_info: LF token              = 198 'Ċ'
0.01.239.152 I print_info: FIM PRE token         = 248060 '<|fim_prefix|>'
0.01.239.153 I print_info: FIM SUF token         = 248062 '<|fim_suffix|>'
0.01.239.154 I print_info: FIM MID token         = 248061 '<|fim_middle|>'
0.01.239.155 I print_info: FIM PAD token         = 248063 '<|fim_pad|>'
0.01.239.157 I print_info: FIM REP token         = 248064 '<|repo_name|>'
0.01.239.157 I print_info: FIM SEP token         = 248065 '<|file_sep|>'
0.01.239.159 I print_info: EOG token             = 248044 '<|endoftext|>'
0.01.239.160 I print_info: EOG token             = 248046 '<|im_end|>'
0.01.239.161 I print_info: EOG token             = 248063 '<|fim_pad|>'
0.01.239.162 I print_info: EOG token             = 248064 '<|repo_name|>'
0.01.239.162 I print_info: EOG token             = 248065 '<|file_sep|>'
0.01.239.163 I print_info: max token length      = 256
0.01.239.167 I load_tensors: loading model tensors, this can take a while... (load_mode = none)
0.01.240.444 I add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled
0.01.302.141 I load_tensors: enabling prefetch for 'per_layer_token_embd.weight'
0.06.332.220 I load_tensors: offloading output layer to GPU
0.06.332.253 I load_tensors: offloading 40 repeating layers to GPU
0.06.332.254 I load_tensors: offloaded 42/42 layers to GPU
0.06.332.278 I load_tensors:        CUDA0 model buffer size =  2356.57 MiB
0.06.332.281 I load_tensors:    CUDA_Host model buffer size = 16096.81 MiB
0.06.332.284 I load_tensors:   CPU_Mapped model buffer size = 10986.57 MiB
1.26.847.230 I cmn  common_init_: added <|endoftext|> logit bias = -inf
1.26.847.257 I cmn  common_init_: added <|im_end|> logit bias = -inf
1.26.847.260 I cmn  common_init_: added <|fim_pad|> logit bias = -inf
1.26.847.262 I cmn  common_init_: added <|repo_name|> logit bias = -inf
1.26.847.263 I cmn  common_init_: added <|file_sep|> logit bias = -inf
1.26.849.698 I llama_init_from_model: enabling flash_attn since it is required for quantized V cache
1.26.850.388 I llama_context: constructing llama_context
1.26.850.934 I llama_context: n_seq_max             = 1
1.26.850.935 I llama_context: n_ctx                 = 100096
1.26.850.936 I llama_context: n_ctx_seq             = 100096
1.26.850.937 I llama_context: n_batch               = 2048
1.26.850.938 I llama_context: n_ubatch              = 512
1.26.850.939 I llama_context: causal_attn           = 1
1.26.850.941 I llama_context: flash_attn            = enabled
1.26.850.943 I llama_context: kv_unified            = false
1.26.850.951 I llama_context: freq_base             = 10000000.0
1.26.850.956 I llama_context: freq_scale            = 1
1.26.850.957 I llama_context: n_rs_seq              = 2
1.26.850.959 I llama_context: rs_replay             = true
1.26.850.960 I llama_context: n_outputs_max         = 3
1.26.850.961 I llama_context: n_outputs_max_per_seq = 3
1.26.850.963 I llama_context: n_ctx_seq (100096) < n_ctx_train (1048576) -- the full capacity of the model will not be utilized
1.26.852.744 I llama_context:  CUDA_Host  output buffer size =     0.95 MiB
1.26.867.226 I llama_kv_cache:      CUDA0 KV buffer size =  1038.59 MiB
1.26.867.253 I llama_kv_cache: size = 1038.59 MiB (100096 cells,  10 layers,  1/1 seqs), K (q8_0):  519.30 MiB, V (q8_0):  519.30 MiB
1.26.867.262 I llama_kv_cache: n_rot_k = 256, n_embd_head_k_all = 256
1.26.867.263 I llama_kv_cache: n_rot_v = 64, n_embd_head_k_all = 256
1.26.868.009 I init_rotation:      CUDA0 rotation buffer size =     2.66 MiB
1.26.870.119 I llama_memory_recurrent:      CUDA0 RS buffer size =    68.13 MiB
1.26.870.165 I llama_memory_recurrent: size =   68.13 MiB (     1 cells,  40 layers,  1 seqs  2 rs_seq replay), R (f32):    5.62 MiB, S (f32):   62.13 MiB, P (f32):    0.38 MiB
1.26.871.109 I operator(): creating indexer KV cache, size = 100096 cells
1.26.876.485 I llama_kv_cache:      CUDA0 KV buffer size =   259.65 MiB
1.26.876.516 I llama_kv_cache: size =  259.65 MiB (100096 cells,  10 layers,  1/1 seqs), K (q8_0):  259.65 MiB, V (q8_0):    0.00 MiB
1.26.876.522 I llama_kv_cache: n_rot_k = 256, n_embd_head_k_all = 256
1.26.876.523 I llama_kv_cache: n_rot_v = 0, n_embd_head_k_all = 0
1.26.877.238 I init_rotation:      CUDA0 rotation buffer size =     2.50 MiB
1.26.892.107 I impl:      CUDA0 MoE cache size =  1237.67 MiB for 15824.00 MiB of host experts, 0% of the misses on the CPU
1.26.892.136 I impl: 24 layers, q4_K:   480 slots (7.8%, 2.5 tokens worth)
1.26.892.139 I impl: 16 layers, q4_K:   319 slots (7.8%, 2.5 tokens worth)
1.26.892.142 I impl:  1 layers, q4_K:    19 slots (7.4%, 2.4 tokens worth)
1.26.892.156 I sched_reserve: reserving ...
1.26.894.370 I resolve_fused_ops: resolving fused DeepSeek V4 HC support:
1.26.905.585 I resolve_fused_ops: fused DeepSeek V4 HC pre enabled
1.26.913.853 I resolve_fused_ops: fused DeepSeek V4 HC comb enabled
1.26.922.114 I resolve_fused_ops: fused DeepSeek V4 HC post enabled
1.26.922.115 I resolve_fused_ops: resolving fused top-k mask support:
1.26.930.356 I resolve_fused_ops: fused top-k mask enabled
1.26.988.043 I sched_reserve:      CUDA0 compute buffer size =   514.24 MiB
1.26.988.079 I sched_reserve:  CUDA_Host compute buffer size =    46.00 MiB
1.26.988.106 I sched_reserve: graph (pp bs=512, tg bs=1): nodes = 6871 / 7104, splits = 120 / 42, input objects = 6 / 6, input tensors = 20 / 20
1.26.988.109 I sched_reserve: reserve took 95.94 ms, sched copies = 1
1.26.990.845 I cmn          init: llama threadpool init, n_threads = 2
1.26.990.898 I cmn  common_init_: warming up the model with an empty run - please wait ... (--no-warmup to disable)
1.27.917.294 I common_speculative_init_result: creating MTP draft context against the target model 'Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf'
1.27.917.401 I llama_context: constructing llama_context
1.27.917.413 I llama_context: n_seq_max             = 1
1.27.917.414 I llama_context: n_ctx                 = 100096
1.27.917.415 I llama_context: n_ctx_seq             = 100096
1.27.917.416 I llama_context: n_batch               = 2048
1.27.917.416 I llama_context: n_ubatch              = 512
1.27.917.417 I llama_context: causal_attn           = 1
1.27.917.420 I llama_context: flash_attn            = auto
1.27.917.421 I llama_context: kv_unified            = false
1.27.917.426 I llama_context: freq_base             = 10000000.0
1.27.917.429 I llama_context: freq_scale            = 1
1.27.917.430 I llama_context: n_rs_seq              = 0
1.27.917.431 I llama_context: rs_replay             = false
1.27.917.431 I llama_context: n_outputs_max         = 1
1.27.917.432 I llama_context: n_outputs_max_per_seq = 1
1.27.917.434 I llama_context: n_ctx_seq (100096) < n_ctx_train (1048576) -- the full capacity of the model will not be utilized
1.27.917.762 I llama_context:  CUDA_Host  output buffer size =     0.95 MiB
1.27.923.843 I llama_kv_cache:      CUDA0 KV buffer size =   195.50 MiB
1.27.923.863 I llama_kv_cache: size =  195.50 MiB (100096 cells,   1 layers,  1/1 seqs), K (f16):   97.75 MiB, V (f16):   97.75 MiB
1.27.923.872 I llama_kv_cache: n_rot_k = 0, n_embd_head_k_all = 256
1.27.923.873 I llama_kv_cache: n_rot_v = 0, n_embd_head_k_all = 256
1.27.923.934 I llama_memory_recurrent: size =    0.00 MiB (     1 cells,  40 layers,  1 seqs  0 rs_seq), R (f32):    0.00 MiB, S (f32):    0.00 MiB, P (f32):    0.00 MiB
1.27.923.946 I operator(): creating indexer KV cache, size = 100096 cells
1.27.929.587 I llama_kv_cache:      CUDA0 KV buffer size =    48.88 MiB
1.27.929.598 I llama_kv_cache: size =   48.88 MiB (100096 cells,   1 layers,  1/1 seqs), K (f16):   48.88 MiB, V (f16):    0.00 MiB
1.27.929.606 I llama_kv_cache: n_rot_k = 0, n_embd_head_k_all = 256
1.27.929.607 I llama_kv_cache: n_rot_v = 0, n_embd_head_k_all = 0
1.27.929.620 I sched_reserve: reserving ...
1.27.931.180 I resolve_fused_ops: Flash Attention enabled
1.27.931.212 I resolve_fused_ops: resolving fused DeepSeek V4 HC support:
1.27.931.631 I resolve_fused_ops: fused DeepSeek V4 HC pre enabled
1.27.932.143 I resolve_fused_ops: fused DeepSeek V4 HC comb enabled
1.27.932.528 I resolve_fused_ops: fused DeepSeek V4 HC post enabled
1.27.932.557 I resolve_fused_ops: resolving fused top-k mask support:
1.27.932.945 I resolve_fused_ops: fused top-k mask enabled
1.27.961.214 I sched_reserve:      CUDA0 compute buffer size =   237.41 MiB
1.27.961.251 I sched_reserve:  CUDA_Host compute buffer size =    45.96 MiB
1.27.961.258 I sched_reserve: graph (pp bs=512, tg bs=1): nodes = 164 / 164, splits = 5 / 4, input objects = 5 / 5, input tensors = 14 / 14
1.27.961.260 I sched_reserve: reserve took 31.64 ms, sched copies = 1
1.27.965.334 I mtmd_model_loader: model name:   Qwen4-35B-A3B
1.27.965.339 I mtmd_model_loader: description:
1.27.965.341 I mtmd_model_loader: GGUF version: 3
1.27.965.343 I mtmd_model_loader: alignment:    32
1.27.965.344 I mtmd_model_loader: n_tensors:    334
1.27.965.344 I mtmd_model_loader: n_kv:         28
1.27.965.345 I
1.27.965.349 I mtmd_model_loader: has vision encoder
1.27.967.081 I load_hparams: projector:          qwen3vl_merger
1.27.967.107 I load_hparams: n_embd:             1152
1.27.967.108 I load_hparams: n_head:             16
1.27.967.109 I load_hparams: n_ff:               4304
1.27.967.110 I load_hparams: n_layer:            27
1.27.967.112 I load_hparams: ffn_op:             gelu
1.27.967.113 I load_hparams: projection_dim:     2048
1.27.967.115 I
--- vision hparams ---
1.27.967.116 I load_hparams: image_size:         768
1.27.967.117 I load_hparams: patch_size:         16
1.27.967.118 I load_hparams: has_llava_proj:     0
1.27.967.119 I load_hparams: minicpmv_version:   0
1.27.967.119 I load_hparams: n_merge:            2
1.27.967.120 I load_hparams: n_wa_pattern: 0
1.27.967.122 I load_hparams: image_min_pixels:   2150400 (custom value)
1.27.967.123 I load_hparams: image_max_pixels:   2166784
1.27.967.124 W load_hparams: image max tokens is capped to 2116 by default, the model supports up to 4096
1.27.967.126 W load_hparams: use --image-max-tokens to raise it, this needs more memory
1.27.967.126 I
1.27.967.130 I load_hparams: model size:         860.98 MiB
1.27.967.132 I load_hparams: metadata size:      0.12 MiB
1.48.085.783 I mtmd_backends: using CUDA0 backend
1.48.106.875 I get_dummy_batch: warmup with image size = 1472 x 1472
1.48.132.309 I reserve_compute_meta: graph splits = 1, nodes = 823
1.48.132.490 I warmup: flash attention is enabled
1.48.136.250 I mtmd_context:      CUDA0 compute buffer size =   248.10 MiB
1.48.136.254 I mtmd_context:        CPU compute buffer size =    24.93 MiB
1.48.137.086 I srv    load_model: loaded multimodal model, 'mmproj-BF16.gguf'
1.48.138.298 I cmn  common_conte: the context supports bounded partial sequence removal
1.48.138.306 I srv    load_model: initializing, n_slots = 1, n_ctx_slot = 100096, kv_unified = 'false'
1.48.140.256 I spec common_specu: adding speculative implementation 'draft-mtp'
1.48.140.283 I spec common_specu: - n_max=2, n_min=0, p_min=0.40, n_embd=8192, backend_sampling=1
1.48.140.287 I spec common_specu: - gpu_layers=-1, cache_k=f16, cache_v=f16, ctx_tgt=yes, ctx_dft=yes, devices=[default]
1.48.142.057 I h_nextn_dev_alloc:      CUDA0 h_nextn buffer size =    64.03 MiB
1.48.142.102 I spec common_specu: - target h rows on the device: yes
1.48.146.767 I sched_reserve: reserving ...
1.48.178.013 I sched_reserve:      CUDA0 compute buffer size =   237.41 MiB
1.48.178.022 I sched_reserve:  CUDA_Host compute buffer size =    45.96 MiB
1.48.178.031 I sched_reserve: graph (pp bs=512, tg bs=1): nodes = 170 / 170, splits = 5 / 4, input objects = 6 / 6, input tensors = 14 / 14
1.48.178.034 I sched_reserve: reserve took 31.22 ms, sched copies = 1
1.48.307.514 I srv    load_model: speculative decoding context initialized
1.48.308.241 I slot   load_model: id  0 | task -1 | new slot, n_ctx = 100096
1.48.309.151 I srv    load_model: prompt cache is enabled, size limit: 1024 MiB
1.48.309.163 I srv    load_model: use `--cache-ram 0` to disable the prompt cache
1.48.309.165 I srv    load_model: for more info see https://github.com/ggml-org/llama.cpp/pull/16391
1.48.309.167 I srv    load_model: context checkpoints enabled, max = 32, min spacing = 8192
1.48.311.063 I srv          init: idle slots will be saved to prompt cache upon starting a new task
1.48.370.892 I srv          init: init: chat template, example_format: '<|im_start|>system
Reasoning effort is set to xhigh.<|im_end|>
<|im_start|>system
You are a helpful assistant<|im_end|>
<|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
<think></think>Hi there<|im_end|>
<|im_start|>user
How are you?<|im_end|>
<|im_start|>assistant
<think>'
1.48.372.247 I srv          init: init: chat template, thinking = 1
1.48.373.117 I srv          init: preserve_reasoning kwarg: true
1.48.373.129 W srv          init: chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)
1.48.374.167 I srv  server_run_i: model loaded
1.48.377.314 I srv  server_on_li: listening on http://127.0.0.1:8080
1.48.378.568 I srv  update_slots: all slots are idle
2.33.533.889 I srv  server_strea: conv_id=6be3d136-695d-4456-87d8-347fa5a664b9 (empty=0)
2.36.941.646 I slot       select: id  0 | task -1 |  - skipping, slot is empty
2.36.941.670 I slot       select: id  0 | task -1 | selected slot by LRU, n_tokens = 0, t_last = -1
2.36.941.932 I srv  update_promp: updating prompt cache
2.36.941.940 I srv   find_better:  - looking for better prompt, base f_keep = -1.000, f_sim = 0.000
2.36.942.530 I srv        update:  - cache state: 0 prompts, 0.000 MiB (limits: 1024.000 MiB, 100096 tokens, 1073741824 est)
2.36.942.534 I srv  update_promp: prompt cache update took 0.60 ms
2.36.945.611 I cmn  common_reaso: activated, budget=16384 tokens
2.36.946.095 I slot launch_slot_: id  0 | task -1 | sampler chain: logits -> ?penalties -> ?dry -> ?top-n-sigma -> top-k -> ?typical -> top-p -> ?min-p -> ?xtc -> ?temp-ext -> dist
2.36.946.136 I slot launch_slot_: id  0 | task -1 | sampler params:
        repeat_last_n = 64, repeat_penalty = 1.000, frequency_penalty = 0.000, presence_penalty = 0.000
        dry_multiplier = 0.000, dry_base = 1.750, dry_allowed_length = 2, dry_penalty_last_n = 64
        top_k = 20, top_p = 0.950, min_p = 0.000, xtc_probability = 0.000, xtc_threshold = 0.100, typical_p = 1.000, top_n_sigma = -1.000, temp = 1.000
        mirostat = 0, mirostat_lr = 0.100, mirostat_ent = 5.000, adaptive_target = -1.000, adaptive_decay = 0.900
2.36.946.143 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
2.36.948.845 I slot   operator(): id  0 | task 0 | new prompt, n_ctx_slot = 100096, n_keep = 0, task.n_tokens = 33545
2.36.948.888 I slot   operator(): id  0 | task 0 | cached n_tokens = 0, memory_seq_rm [0, end)
2.36.949.865 I sched_reserve: reserving ...
2.37.012.858 I sched_reserve:      CUDA0 compute buffer size =   514.24 MiB
2.37.012.869 I sched_reserve:  CUDA_Host compute buffer size =    46.00 MiB
2.37.012.879 I sched_reserve: graph (pp bs=512, tg bs=1): nodes = 6864 / 7104, splits = 122 / 42, input objects = 7 / 7, input tensors = 21 / 21
2.37.012.881 I sched_reserve: reserve took 62.95 ms, sched copies = 1
2.39.361.451 I slot   operator(): id  0 | task 0 | cached n_tokens = 350, memory_seq_rm [350, end)
2.39.403.379 I slot create_check: id  0 | task 0 | created context checkpoint 1 of 32 (pos_min = 349, pos_max = 349, n_tokens = 350, size = 68.164 MiB)
2.39.573.179 I slot   operator(): id  0 | task 0 | cached n_tokens = 354, memory_seq_rm [354, end)
2.39.573.263 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 354, n_chunks = 1
2.48.499.194 I decoding image batch 1/1, n_tokens_batch = 2048
2.50.607.932 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 1, n_diff = 0
2.52.665.705 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 2, n_diff = 0
2.54.770.198 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 3, n_diff = 0
2.57.027.422 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 1, n_diff = 0
2.57.089.299 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 2, n_diff = 0
2.57.152.253 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 3, n_diff = 0
2.57.215.514 I image decoded (batch 1/1) in 8715 ms
2.57.366.208 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   2404, progress = 0.07, t =  20.41 s / 117.79 tokens per second
2.57.366.218 I slot   operator(): id  0 | task 0 | cached n_tokens = 2404, memory_seq_rm [420, end)
2.57.367.648 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 2404, n_chunks = 1
3.06.427.731 I decoding image batch 1/1, n_tokens_batch = 2048
3.08.657.512 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 4, n_diff = 0
3.10.815.393 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 5, n_diff = 0
3.12.976.869 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 6, n_diff = 0
3.15.252.002 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 4, n_diff = 0
3.15.323.816 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 5, n_diff = 0
3.15.398.644 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 6, n_diff = 0
3.15.473.020 I image decoded (batch 1/1) in 9044 ms
3.15.566.748 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   4454, progress = 0.13, t =  38.61 s / 115.37 tokens per second
3.15.566.757 I slot   operator(): id  0 | task 0 | cached n_tokens = 4454, memory_seq_rm [486, end)
3.15.568.042 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 4454, n_chunks = 1
3.24.520.970 I decoding image batch 1/1, n_tokens_batch = 2046
3.26.821.178 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 7, n_diff = 0
3.29.102.784 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 8, n_diff = 0
3.31.413.387 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 9, n_diff = 0
3.33.814.837 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 7, n_diff = 0
3.33.896.159 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 8, n_diff = 0
3.33.979.329 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 9, n_diff = 0
3.34.063.911 I image decoded (batch 1/1) in 9542 ms
3.34.157.088 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   6502, progress = 0.19, t =  57.20 s / 113.68 tokens per second
3.34.157.128 I slot   operator(): id  0 | task 0 | cached n_tokens = 6502, memory_seq_rm [554, end)
3.34.158.566 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 6502, n_chunks = 1
3.43.217.224 I decoding image batch 1/1, n_tokens_batch = 2046
3.45.562.375 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 10, n_diff = 0
3.47.855.627 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 11, n_diff = 0
3.50.144.265 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 12, n_diff = 0
3.52.566.588 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 10, n_diff = 0
3.52.656.532 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 11, n_diff = 0
3.52.746.400 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 12, n_diff = 0
3.52.837.607 I image decoded (batch 1/1) in 9619 ms
3.52.921.769 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =   8550, progress = 0.25, t =  75.96 s / 112.56 tokens per second
3.52.921.778 I slot   operator(): id  0 | task 0 | cached n_tokens = 8550, memory_seq_rm [622, end)
3.52.923.127 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 8550, n_chunks = 1
4.02.099.504 I decoding image batch 1/1, n_tokens_batch = 2046
4.04.544.919 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 13, n_diff = 0
4.06.909.008 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 14, n_diff = 0
4.09.330.991 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 15, n_diff = 0
4.11.889.901 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 13, n_diff = 0
4.11.989.677 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 14, n_diff = 0
4.12.088.088 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 15, n_diff = 0
4.12.187.822 I image decoded (batch 1/1) in 10087 ms
4.12.273.605 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  10598, progress = 0.32, t =  95.31 s / 111.20 tokens per second
4.12.273.614 I slot   operator(): id  0 | task 0 | cached n_tokens = 10598, memory_seq_rm [690, end)
4.12.275.133 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 10598, n_chunks = 1
4.22.444.009 I decoding image batch 1/2, n_tokens_batch = 2048
4.24.925.272 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 16, n_diff = 0
4.27.369.965 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 17, n_diff = 0
4.29.853.269 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 18, n_diff = 0
4.32.459.591 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 16, n_diff = 0
4.32.561.942 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 17, n_diff = 0
4.32.665.676 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 18, n_diff = 0
4.32.773.150 I image decoded (batch 1/2) in 10328 ms
4.32.773.181 I decoding image batch 2/2, n_tokens_batch = 108
4.33.983.617 I image decoded (batch 2/2) in 1210 ms
4.34.070.223 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  12756, progress = 0.38, t = 117.10 s / 108.93 tokens per second
4.34.070.272 I slot   operator(): id  0 | task 0 | cached n_tokens = 12756, memory_seq_rm [741, end)
4.34.071.979 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 12756, n_chunks = 1
4.44.327.544 I decoding image batch 1/2, n_tokens_batch = 2048
4.46.947.390 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 19, n_diff = 0
4.49.521.358 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 20, n_diff = 0
4.52.121.092 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 21, n_diff = 0
4.54.854.481 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 19, n_diff = 0
4.54.969.333 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 20, n_diff = 0
4.55.084.609 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 21, n_diff = 0
4.55.202.062 I image decoded (batch 1/2) in 10874 ms
4.55.202.095 I decoding image batch 2/2, n_tokens_batch = 91
4.55.214.029 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 22, n_diff = 0
4.56.334.791 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 22, n_diff = 0
4.56.365.382 I image decoded (batch 2/2) in 1163 ms
4.56.454.459 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  14897, progress = 0.44, t = 139.49 s / 106.80 tokens per second
4.56.454.501 I slot   operator(): id  0 | task 0 | cached n_tokens = 14897, memory_seq_rm [812, end)
4.56.456.313 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 14897, n_chunks = 1
5.06.089.225 I decoding image batch 1/1, n_tokens_batch = 2048
5.08.811.950 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 23, n_diff = 0
5.11.465.672 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 24, n_diff = 0
5.14.066.226 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 25, n_diff = 0
5.16.875.143 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 23, n_diff = 0
5.16.997.405 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 24, n_diff = 0
5.17.120.487 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 25, n_diff = 0
5.17.245.764 I image decoded (batch 1/1) in 11155 ms
5.17.339.634 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  16947, progress = 0.51, t = 160.37 s / 105.68 tokens per second
5.17.339.680 I slot   operator(): id  0 | task 0 | cached n_tokens = 16947, memory_seq_rm [878, end)
5.17.341.457 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 16947, n_chunks = 1
5.26.970.508 I decoding image batch 1/1, n_tokens_batch = 2048
5.29.730.058 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 26, n_diff = 0
5.32.435.750 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 27, n_diff = 0
5.35.184.868 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 28, n_diff = 0
5.38.121.033 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 26, n_diff = 0
5.38.252.197 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 27, n_diff = 0
5.38.386.242 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 28, n_diff = 0
5.38.522.509 I image decoded (batch 1/1) in 11551 ms
5.38.613.854 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  18997, progress = 0.57, t = 181.64 s / 104.59 tokens per second
5.38.613.895 I slot   operator(): id  0 | task 0 | cached n_tokens = 18997, memory_seq_rm [944, end)
5.38.615.690 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 18997, n_chunks = 1
5.48.363.254 I decoding image batch 1/1, n_tokens_batch = 2048
5.51.236.022 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 29, n_diff = 0
5.54.080.273 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 30, n_diff = 0
5.56.916.780 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 31, n_diff = 0
5.59.947.943 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 29, n_diff = 0
6.00.088.673 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 30, n_diff = 0
6.00.230.961 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 31, n_diff = 0
6.00.374.389 I image decoded (batch 1/1) in 12010 ms
6.00.468.978 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  21047, progress = 0.63, t = 203.49 s / 103.43 tokens per second
6.00.469.023 I slot   operator(): id  0 | task 0 | cached n_tokens = 21047, memory_seq_rm [1010, end)
6.00.470.484 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 21047, n_chunks = 1
6.10.335.900 I decoding image batch 1/2, n_tokens_batch = 2048
6.13.383.205 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 32, n_diff = 0
6.16.348.750 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 33, n_diff = 0
6.19.327.398 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 34, n_diff = 0
6.22.441.697 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 32, n_diff = 0
6.22.588.791 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 33, n_diff = 0
6.22.738.182 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 34, n_diff = 0
6.22.889.446 I image decoded (batch 1/2) in 12552 ms
6.22.889.482 I decoding image batch 2/2, n_tokens_batch = 19
6.23.483.248 I image decoded (batch 2/2) in 594 ms
6.23.596.336 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  23116, progress = 0.69, t = 226.62 s / 102.00 tokens per second
6.23.596.378 I slot   operator(): id  0 | task 0 | cached n_tokens = 23116, memory_seq_rm [1065, end)
6.23.599.059 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 23116, n_chunks = 1
6.33.470.842 I decoding image batch 1/1, n_tokens_batch = 2048
6.36.465.351 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 35, n_diff = 0
6.39.426.634 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 36, n_diff = 0
6.42.390.208 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 37, n_diff = 0
6.45.569.554 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 35, n_diff = 0
6.45.726.726 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 36, n_diff = 0
6.45.883.643 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 37, n_diff = 0
6.46.043.138 I image decoded (batch 1/1) in 12571 ms
6.46.140.861 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  25166, progress = 0.75, t = 249.16 s / 101.00 tokens per second
6.46.140.901 I slot   operator(): id  0 | task 0 | cached n_tokens = 25166, memory_seq_rm [1131, end)
6.46.142.346 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 25166, n_chunks = 1
6.56.071.311 I decoding image batch 1/1, n_tokens_batch = 2048
6.59.205.587 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 38, n_diff = 0
7.02.249.500 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 39, n_diff = 0
7.05.316.084 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 40, n_diff = 0
7.08.577.274 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 38, n_diff = 0
7.08.741.929 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 39, n_diff = 0
7.08.910.510 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 40, n_diff = 0
7.09.079.794 I image decoded (batch 1/1) in 13007 ms
7.09.179.023 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  27216, progress = 0.81, t = 272.20 s / 99.99 tokens per second
7.09.179.078 I slot   operator(): id  0 | task 0 | cached n_tokens = 27216, memory_seq_rm [1197, end)
7.09.180.749 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 27216, n_chunks = 1
7.19.177.809 I decoding image batch 1/2, n_tokens_batch = 2048
7.22.274.870 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 41, n_diff = 0
7.25.210.144 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 42, n_diff = 0
7.28.286.794 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 43, n_diff = 0
7.31.591.900 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 41, n_diff = 0
7.31.765.407 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 42, n_diff = 0
7.31.940.077 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 43, n_diff = 0
7.32.117.785 I image decoded (batch 1/2) in 12939 ms
7.32.117.817 I decoding image batch 2/2, n_tokens_batch = 19
7.32.709.050 I image decoded (batch 2/2) in 591 ms
7.32.811.058 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  29285, progress = 0.87, t = 295.83 s / 98.99 tokens per second
7.32.811.107 I slot   operator(): id  0 | task 0 | cached n_tokens = 29285, memory_seq_rm [1252, end)
7.32.812.954 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 29285, n_chunks = 1
7.42.879.897 I decoding image batch 1/2, n_tokens_batch = 2048
7.46.138.163 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 44, n_diff = 0
7.49.245.585 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 45, n_diff = 0
7.52.452.937 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 46, n_diff = 0
7.55.893.192 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 44, n_diff = 0
7.56.077.991 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 45, n_diff = 0
7.56.261.065 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 46, n_diff = 0
7.56.446.077 I image decoded (batch 1/2) in 13565 ms
7.56.446.111 I decoding image batch 2/2, n_tokens_batch = 19
7.57.092.841 I image decoded (batch 2/2) in 647 ms
7.57.210.403 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  31354, progress = 0.93, t = 320.22 s / 97.91 tokens per second
7.57.210.451 I slot   operator(): id  0 | task 0 | cached n_tokens = 31354, memory_seq_rm [1307, end)
7.57.212.687 I slot encode_mtmd_: id  0 | task 0 | encoding mtmd batch from idx = 31354, n_chunks = 1
8.08.158.883 I decoding image batch 1/2, n_tokens_batch = 2048
8.11.520.928 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 47, n_diff = 0
8.14.821.027 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 48, n_diff = 0
8.18.178.240 I sched_graph_realloc: graph reallocation: nodes = 7270 (changed = 0), splits = 122, n_same = 49, n_diff = 0
8.21.786.561 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 47, n_diff = 0
8.21.975.885 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 48, n_diff = 0
8.22.168.315 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 49, n_diff = 0
8.22.362.899 I image decoded (batch 1/2) in 14202 ms
8.22.362.936 I decoding image batch 2/2, n_tokens_batch = 122
8.23.906.363 I image decoded (batch 2/2) in 1544 ms
8.24.424.439 I slot print_timing: id  0 | task 0 | prompt processing, n_tokens =  33541, progress = 1.00, t = 347.40 s / 96.55 tokens per second
8.24.424.486 I slot   operator(): id  0 | task 0 | cached n_tokens = 33541, memory_seq_rm [1386, end)
8.24.424.730 I slot init_sampler: id  0 | task 0 | init sampler, took 0.14 ms, tokens: text = 405, total = 33545
8.24.465.379 I slot create_check: id  0 | task 0 | created context checkpoint 2 of 32 (pos_min = 1385, pos_max = 1385, n_tokens = 33541, size = 68.164 MiB)
8.24.474.871 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 50, n_diff = 0
8.24.734.452 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 51, n_diff = 0
8.27.544.317 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 52, n_diff = 0
8.31.133.454 I slot print_timing: id  0 | task 0 | n_gen =    101, tg =  15.43 t/s, tg_3s =  15.59 t/s
8.34.184.664 I slot print_timing: id  0 | task 0 | n_gen =    151, tg =  15.74 t/s, tg_3s =  16.39 t/s
8.37.194.363 I slot print_timing: id  0 | task 0 | n_gen =    194, tg =  15.39 t/s, tg_3s =  14.29 t/s
8.40.195.382 I slot print_timing: id  0 | task 0 | n_gen =    241, tg =  15.44 t/s, tg_3s =  15.66 t/s
8.40.544.719 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 50, n_diff = 0
8.40.565.966 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 53, n_diff = 0
8.40.720.195 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 51, n_diff = 0
8.43.208.541 I slot print_timing: id  0 | task 0 | n_gen =    288, tg =  15.47 t/s, tg_3s =  15.60 t/s
8.46.301.616 I slot print_timing: id  0 | task 0 | n_gen =    331, tg =  15.24 t/s, tg_3s =  13.90 t/s
8.49.469.009 I slot print_timing: id  0 | task 0 | n_gen =    378, tg =  15.19 t/s, tg_3s =  14.84 t/s
8.52.600.406 I slot print_timing: id  0 | task 0 | n_gen =    427, tg =  15.24 t/s, tg_3s =  15.65 t/s
8.55.602.356 I slot print_timing: id  0 | task 0 | n_gen =    478, tg =  15.41 t/s, tg_3s =  16.99 t/s
8.57.372.378 I sched_graph_realloc: graph reallocation: nodes = 7350 (changed = 0), splits = 42, n_same = 54, n_diff = 0
8.58.725.116 I slot print_timing: id  0 | task 0 | n_gen =    520, tg =  15.23 t/s, tg_3s =  13.45 t/s
9.01.769.105 I slot print_timing: id  0 | task 0 | n_gen =    557, tg =  14.98 t/s, tg_3s =  12.16 t/s
9.04.806.837 I slot print_timing: id  0 | task 0 | n_gen =    594, tg =  14.77 t/s, tg_3s =  12.18 t/s
9.07.863.686 I slot print_timing: id  0 | task 0 | n_gen =    650, tg =  15.02 t/s, tg_3s =  18.32 t/s
9.10.865.535 I slot print_timing: id  0 | task 0 | n_gen =    707, tg =  15.28 t/s, tg_3s =  18.99 t/s
9.13.615.282 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 52, n_diff = 0
9.13.631.996 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 55, n_diff = 0
9.13.926.571 I slot print_timing: id  0 | task 0 | n_gen =    765, tg =  15.51 t/s, tg_3s =  18.95 t/s
9.14.497.204 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 56, n_diff = 0
9.17.043.986 I slot print_timing: id  0 | task 0 | n_gen =    822, tg =  15.67 t/s, tg_3s =  18.29 t/s
9.20.141.956 I slot print_timing: id  0 | task 0 | n_gen =    874, tg =  15.73 t/s, tg_3s =  16.79 t/s
9.23.189.154 I slot print_timing: id  0 | task 0 | n_gen =    921, tg =  15.72 t/s, tg_3s =  15.43 t/s
9.26.247.405 I slot print_timing: id  0 | task 0 | n_gen =    963, tg =  15.62 t/s, tg_3s =  13.73 t/s
9.29.363.073 I slot print_timing: id  0 | task 0 | n_gen =   1015, tg =  15.67 t/s, tg_3s =  16.69 t/s
9.29.373.435 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 53, n_diff = 0
9.29.388.694 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 57, n_diff = 0
9.32.426.656 I slot print_timing: id  0 | task 0 | n_gen =   1064, tg =  15.69 t/s, tg_3s =  16.00 t/s
9.35.451.951 I slot print_timing: id  0 | task 0 | n_gen =   1118, tg =  15.78 t/s, tg_3s =  17.85 t/s
9.38.616.723 I slot print_timing: id  0 | task 0 | n_gen =   1174, tg =  15.86 t/s, tg_3s =  17.70 t/s
9.41.695.596 I slot print_timing: id  0 | task 0 | n_gen =   1229, tg =  15.94 t/s, tg_3s =  17.87 t/s
9.44.531.646 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 54, n_diff = 0
9.44.550.656 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 58, n_diff = 0
9.44.696.055 I slot print_timing: id  0 | task 0 | n_gen =   1274, tg =  15.91 t/s, tg_3s =  15.00 t/s
9.47.738.065 I slot print_timing: id  0 | task 0 | n_gen =   1323, tg =  15.91 t/s, tg_3s =  16.11 t/s
9.50.741.113 I slot print_timing: id  0 | task 0 | n_gen =   1368, tg =  15.88 t/s, tg_3s =  14.99 t/s
9.53.896.126 I slot print_timing: id  0 | task 0 | n_gen =   1415, tg =  15.85 t/s, tg_3s =  14.90 t/s
9.57.056.360 I slot print_timing: id  0 | task 0 | n_gen =   1467, tg =  15.87 t/s, tg_3s =  16.46 t/s
10.00.103.244 I slot print_timing: id  0 | task 0 | n_gen =   1515, tg =  15.86 t/s, tg_3s =  15.76 t/s
10.00.880.127 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 59, n_diff = 0
10.03.205.816 I slot print_timing: id  0 | task 0 | n_gen =   1558, tg =  15.80 t/s, tg_3s =  13.86 t/s
10.06.211.384 I slot print_timing: id  0 | task 0 | n_gen =   1611, tg =  15.85 t/s, tg_3s =  17.64 t/s
10.08.458.933 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 60, n_diff = 0
10.09.220.167 I slot print_timing: id  0 | task 0 | n_gen =   1655, tg =  15.82 t/s, tg_3s =  14.63 t/s
10.12.347.788 I slot print_timing: id  0 | task 0 | n_gen =   1695, tg =  15.73 t/s, tg_3s =  12.79 t/s
10.15.359.658 I slot print_timing: id  0 | task 0 | n_gen =   1735, tg =  15.66 t/s, tg_3s =  13.28 t/s
10.18.487.486 I slot print_timing: id  0 | task 0 | n_gen =   1778, tg =  15.61 t/s, tg_3s =  13.75 t/s
10.18.845.831 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 61, n_diff = 0
10.19.017.973 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 62, n_diff = 0
10.21.608.245 I slot print_timing: id  0 | task 0 | n_gen =   1830, tg =  15.64 t/s, tg_3s =  16.66 t/s
10.24.762.875 I slot print_timing: id  0 | task 0 | n_gen =   1884, tg =  15.68 t/s, tg_3s =  17.12 t/s
10.27.870.674 I slot print_timing: id  0 | task 0 | n_gen =   1926, tg =  15.62 t/s, tg_3s =  13.52 t/s
10.30.900.323 I slot print_timing: id  0 | task 0 | n_gen =   1971, tg =  15.61 t/s, tg_3s =  14.85 t/s
10.33.928.740 I slot print_timing: id  0 | task 0 | n_gen =   2019, tg =  15.61 t/s, tg_3s =  15.85 t/s
10.35.077.082 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 55, n_diff = 0
10.35.096.697 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 63, n_diff = 0
10.36.975.604 I slot print_timing: id  0 | task 0 | n_gen =   2063, tg =  15.58 t/s, tg_3s =  14.44 t/s
10.40.072.604 I slot print_timing: id  0 | task 0 | n_gen =   2117, tg =  15.63 t/s, tg_3s =  17.44 t/s
10.43.119.646 I slot print_timing: id  0 | task 0 | n_gen =   2169, tg =  15.66 t/s, tg_3s =  17.07 t/s
10.46.133.323 I slot print_timing: id  0 | task 0 | n_gen =   2210, tg =  15.61 t/s, tg_3s =  13.61 t/s
10.49.296.708 I slot print_timing: id  0 | task 0 | n_gen =   2255, tg =  15.58 t/s, tg_3s =  14.23 t/s
10.52.014.107 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 56, n_diff = 0
10.52.033.928 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 64, n_diff = 0
10.52.320.255 I slot print_timing: id  0 | task 0 | n_gen =   2301, tg =  15.58 t/s, tg_3s =  15.22 t/s
10.55.388.495 I slot print_timing: id  0 | task 0 | n_gen =   2348, tg =  15.57 t/s, tg_3s =  15.32 t/s
10.58.520.291 I slot print_timing: id  0 | task 0 | n_gen =   2396, tg =  15.57 t/s, tg_3s =  15.33 t/s
11.01.563.964 I slot print_timing: id  0 | task 0 | n_gen =   2444, tg =  15.57 t/s, tg_3s =  15.77 t/s
11.04.595.897 I slot print_timing: id  0 | task 0 | n_gen =   2497, tg =  15.61 t/s, tg_3s =  17.48 t/s
11.07.506.229 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 57, n_diff = 0
11.07.524.681 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 65, n_diff = 0
11.07.681.264 I slot print_timing: id  0 | task 0 | n_gen =   2553, tg =  15.66 t/s, tg_3s =  18.15 t/s
11.10.733.854 I slot print_timing: id  0 | task 0 | n_gen =   2602, tg =  15.66 t/s, tg_3s =  16.05 t/s
11.13.770.504 I slot print_timing: id  0 | task 0 | n_gen =   2645, tg =  15.64 t/s, tg_3s =  14.16 t/s
11.16.805.149 I slot print_timing: id  0 | task 0 | n_gen =   2698, tg =  15.67 t/s, tg_3s =  17.47 t/s
11.19.970.736 I slot print_timing: id  0 | task 0 | n_gen =   2746, tg =  15.66 t/s, tg_3s =  15.16 t/s
11.23.044.908 I slot print_timing: id  0 | task 0 | n_gen =   2784, tg =  15.60 t/s, tg_3s =  12.36 t/s
11.24.373.003 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 58, n_diff = 0
11.24.390.366 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 66, n_diff = 0
11.26.142.544 I slot print_timing: id  0 | task 0 | n_gen =   2830, tg =  15.59 t/s, tg_3s =  14.85 t/s
11.29.294.398 I slot print_timing: id  0 | task 0 | n_gen =   2885, tg =  15.62 t/s, tg_3s =  17.45 t/s
11.32.368.677 I slot print_timing: id  0 | task 0 | n_gen =   2939, tg =  15.65 t/s, tg_3s =  17.57 t/s
11.35.492.957 I slot print_timing: id  0 | task 0 | n_gen =   2991, tg =  15.67 t/s, tg_3s =  16.65 t/s
11.38.494.911 I slot print_timing: id  0 | task 0 | n_gen =   3041, tg =  15.68 t/s, tg_3s =  16.66 t/s
11.39.985.511 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 59, n_diff = 0
11.40.005.541 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 67, n_diff = 0
11.41.497.977 I slot print_timing: id  0 | task 0 | n_gen =   3087, tg =  15.68 t/s, tg_3s =  15.32 t/s
11.44.622.344 I slot print_timing: id  0 | task 0 | n_gen =   3130, tg =  15.65 t/s, tg_3s =  13.76 t/s
11.47.627.607 I slot print_timing: id  0 | task 0 | n_gen =   3165, tg =  15.59 t/s, tg_3s =  11.65 t/s
11.50.792.767 I slot print_timing: id  0 | task 0 | n_gen =   3200, tg =  15.52 t/s, tg_3s =  11.06 t/s
11.53.850.420 I slot print_timing: id  0 | task 0 | n_gen =   3245, tg =  15.51 t/s, tg_3s =  14.72 t/s
11.56.983.599 I slot print_timing: id  0 | task 0 | n_gen =   3283, tg =  15.46 t/s, tg_3s =  12.13 t/s
11.59.219.516 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 68, n_diff = 0
12.00.001.526 I slot print_timing: id  0 | task 0 | n_gen =   3316, tg =  15.40 t/s, tg_3s =  10.94 t/s
12.00.184.350 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 60, n_diff = 0
12.00.201.348 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 69, n_diff = 0
12.03.137.936 I slot print_timing: id  0 | task 0 | n_gen =   3368, tg =  15.41 t/s, tg_3s =  16.58 t/s
12.06.179.962 I slot print_timing: id  0 | task 0 | n_gen =   3410, tg =  15.39 t/s, tg_3s =  13.81 t/s
12.08.677.241 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 70, n_diff = 0
12.09.266.438 I slot print_timing: id  0 | task 0 | n_gen =   3449, tg =  15.35 t/s, tg_3s =  12.64 t/s
12.09.716.549 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 71, n_diff = 0
12.12.327.335 I slot print_timing: id  0 | task 0 | n_gen =   3487, tg =  15.31 t/s, tg_3s =  12.42 t/s
12.15.378.259 I slot print_timing: id  0 | task 0 | n_gen =   3525, tg =  15.27 t/s, tg_3s =  12.46 t/s
12.15.691.619 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 72, n_diff = 0
12.18.495.545 I slot print_timing: id  0 | task 0 | n_gen =   3571, tg =  15.27 t/s, tg_3s =  14.76 t/s
12.18.677.600 I sched_graph_realloc: graph reallocation: nodes = 207 (changed = 0), splits = 4, n_same = 61, n_diff = 0
12.18.699.136 I sched_graph_realloc: graph reallocation: nodes = 7390 (changed = 0), splits = 42, n_same = 73, n_diff = 0
12.21.663.393 I slot print_timing: id  0 | ta


```
