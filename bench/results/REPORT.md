# silica against other servers

Difference is silica relative to the other server: plus means silica is faster. For times it is how many percent longer the other server takes.

## Chat, model set 35b

### plain

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 86.2 / 95.0 | 59.3 | 66.1 | 65.5 | 89.1 | 55.5 | 74.2 | 59.8 | 75.8 | mlx-serve | +2 % | 105 / 95.0 |
| 2 | 109 / 137 | 86.8 | 97.9 | 85.1 | 101 | 86.2 | 93.6 | 89.5 | 81.7 | mlx-serve | +22 % | 203 / 142 |
| 4 | 156 / 191 | 114 | 128 | 75.2 | 122 | 111 | 127 | 125 | 121 | mlx-lm | +35 % | 326 / 393 |
| 8 | 222 / 264 | 150 | 190 | 102 | 158 | 150 | 162 | 176 | 174 | mlx-lm | +28 % | 334 / 467 |
| 16 | 262 / 311 | 155 | 205 (3 / 0) | 126 | 229 | 158 | 176 | 198 | 217 | mlx-serve | +25 % | 538 / 991 |
| 32 | 294 / 339 | 210 | 218 (9 / 0) | 146 | 250 | 216 | 199 | 202 | 256 | vmlx | +24 % | 872 / 2204 |
| 64 | 310 / 337 | 262 | 255 (19 / 0) | 149 | 149 | 246 | 198 | 229 | 245 | llamacpp | +23 % | 1639 / 3276 |
| 128 | 301 / 295 | 277 | 83.1 (104 / 0) | 136 | 113 | 280 | 197 | 0.000 (128 / 0) | 0.000 (128 / 0) | ollama | +7 % | 4572 / 6924 |

### short

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 75.5 / 75.9 | 43.4 | 0.000 (1 / 0) | 30.0 | 54.3 | 39.3 | 59.0 | 0.000 (1 / 0) | 0.000 (1 / 0) | omlx | +28 % | 101 / 141 |
| 8 | 207 / 197 | 126 | — | 37.4 | 58.8 | 122 | 77.7 | — | — | llamacpp | +60 % | 304 / 455 |
| 32 | 255 / 198 | 226 | — | 40.2 | 54.8 | 227 | 76.6 | — | — | ollama | +0 % | 888 / 1342 |
| 128 | 168 / 159 | 84.3 | — | 27.2 | 58.8 | 71.7 | 70.7 | — | — | llamacpp | +94 % | 5138 / 41046 |

### long_prompt

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29.1 / 25.0 | 21.5 | 0.000 (1 / 0) | 19.0 | 24.4 | 22.7 | 23.5 | 0.000 (1 / 0) | 0.000 (1 / 0) | mlx-serve | +11 % | 3353 / 3696 |
| 8 | 33.4 / 30.0 | 27.0 | — | 23.1 | 23.7 | 31.6 | 22.0 | — | — | ollama | +0 % | 27486 / 16961 |
| 32 | 32.1 / 30.7 | 23.2 | — | 23.6 | 24.2 | 27.8 | 21.5 | — | — | ollama | +13 % | 81268 / 66775 |

### multi_turn

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 34.5 / 80.1 | 26.4 | 0.000 (1 / 0) | 27.7 | 34.9 | 28.8 | 39.6 | 0.000 (1 / 0) | 0.000 (1 / 0) | omlx | +45 % | 727 / 1424 |
| 8 | 49.4 / 165 | 39.1 | — | 33.3 | 43.8 | 49.1 | 42.1 | — | — | ollama | +119 % | 5624 / 9237 |
| 32 | 56.6 / 208 | 39.5 | — | 36.6 | 48.2 | 44.6 | 40.1 | — | — | mlx-serve | +174 % | 15376 / 23829 |

### json_schema

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 70.6 / 76.3 | 44.7 | 0.000 (1 / 0) | 23.8 | 52.4 | 41.6 | 40.9 | 0.000 (1 / 0) | 0.000 (1 / 0) | mlx-serve | +40 % | 106 / 104 |
| 8 | 192 / 204 | 108 | — | 27.1 | 53.0 | 104 | 94.1 | — | — | llamacpp | +83 % | 314 / 598 |
| 32 | 178 / 204 | 159 | — | 26.8 | 50.9 | 154 | 84.1 | — | — | llamacpp | +20 % | 1016 / 2268 |
| 128 | 150 / 162 | 69.9 | — | 18.5 | 50.6 | 65.8 | 85.5 | — | — | omlx | +82 % | 5392 / 18566 |

### tool_call

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 52.5 / 73.4 | 40.3 (0 / 1) | 0.000 (1 / 0) | 20.4 (0 / 1) | 60.4 | 36.2 (0 / 1) | 30.7 | 0.000 (1 / 0) | 0.000 (1 / 0) | mlx-serve | +4 % | 440 / 427 |
| 8 | 125 / 177 | 56.6 (0 / 6) | — | 28.7 (0 / 8) | 60.6 | 53.8 (0 / 1) | 82.8 | — | — | omlx | +82 % | 1469 / 2417 |
| 32 | 158 / 181 | 53.6 (0 / 26) | — | 27.7 (0 / 32) | 62.4 | 54.6 (0 / 5) | 71.2 | — | — | omlx | +138 % | 4874 / 10411 |
| 128 | 160 / 169 (6 bad) | 44.4 (0 / 124) | — | 18.5 (0 / 128) | 59.6 (0 / 18) | 28.4 (0 / 60) | 65.7 (0 / 1) | — | — | — | — | — |

## Chat, model set 8b

### plain

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 69.9 / 58.0 | 56.2 | 59.1 | 60.0 | 70.2 | 40.1 | 51.3 | 53.6 | 68.2 | mlx-serve | -9 % | 139 / 103 |
| 2 | 118 / 80.2 | 49.7 | 81.3 | 78.9 | 100 | 48.7 | 67.1 | 70.9 | 61.0 | mlx-serve | -1 % | 212 / 136 |
| 4 | 174 / 134 | 93.1 | 135 | 83.9 | 146 | 95.2 | 110 | 102 | 108 | mlx-serve | +6 % | 297 / 211 |
| 8 | 324 / 247 | 173 | 259 | 69.3 | 217 | 176 | 165 | 176 | 200 | mlx-lm | +10 % | 520 / 465 |
| 16 | 375 / 299 | 218 | 232 (4 / 0) | 116 | 215 | 240 | 172 | 203 | 247 | vmlx | +37 % | 985 / 671 |
| 32 | 444 / 357 | 280 | 182 (14 / 0) | 180 | 250 | 287 | 216 | 257 | 212 | ollama | +39 % | 1530 / 2628 |
| 64 | 459 / 378 | 0.000 (64 / 0) | 251 (13 / 0) | 169 | 110 | 177 | 199 | 17.4 (60 / 0) | 225 | vmlx | +86 % | 2692 / 2304 |
| 128 | 398 / 341 | 0.000 (128 / 0) | 265 (74 / 0) | 153 | 82.7 | 73.1 | 181 | 0.000 (128 / 0) | 224 | vmlx | +65 % | 7112 / 4841 |

### short

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 63.5 / 63.2 | 37.7 | 50.8 | 30.9 | 42.9 | 35.8 | 50.1 | 0.000 (1 / 0) | 53.4 | vmlx | +19 % | 100 / 115 |
| 8 | 168 / 166 | 108 | 99.7 (1 / 0) | 38.5 | 45.1 | 99.9 | 76.3 | — | 63.5 | llamacpp | +55 % | 396 / 723 |
| 32 | 258 / 216 | 155 | 134 (13 / 0) | 62.2 | 53.5 | 155 | 98.9 | — | 94.4 | ollama | +53 % | 1276 / 2064 |
| 128 | 250 / 217 | 0.000 (128 / 0) | 52.9 (99 / 0) | 41.2 | 59.5 | 38.9 | 85.9 | — | 73.5 | omlx | +172 % | 4719 / 23817 |

### long_prompt

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16.9 / 62.0 | 11.7 | 0.000 (1 / 0) | 10.6 | 13.7 | 11.7 | 11.8 | 0.000 (1 / 0) | 46.2 | vmlx | -15 % | 2827 / 680 |
| 8 | 18.9 / 136 | 13.5 | — | 11.1 | 11.9 | 14.5 | 12.2 | — | 119 | vmlx | -35 % | 23956 / 3250 |
| 32 | 14.7 / 24.4 | 14.6 | — | 11.3 | 12.4 | 15.4 | 12.6 | — | 0.000 (32 / 0) | ollama | +27 % | 136078 / 127547 |

### multi_turn

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 21.0 / 61.6 | 18.6 | 0.000 (1 / 0) | 15.5 | 18.6 | 18.7 | 19.5 | 0.000 (1 / 0) | 0.000 (1 / 0) | omlx | +112 % | 1144 / 2363 |
| 8 | 33.5 / 178 | 25.4 | — | 18.2 | 26.0 | 25.4 | 21.6 | — | — | mlx-serve | +307 % | 8141 / 10957 |
| 32 | 32.9 / 197 | 28.0 | — | 21.2 | 25.5 | 26.3 | 21.9 | — | — | llamacpp | +310 % | 25268 / 57180 |

### json_schema

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 59.2 / 59.2 | 33.7 | 0.000 (1 / 0) | 23.5 | 47.1 | 34.8 | 31.3 | 0.000 (1 / 0) | 0.000 (1 / 0) | mlx-serve | +26 % | 77.0 / 124 |
| 8 | 186 / 187 | 96.5 | — | 26.4 | 47.5 | 79.3 | 35.5 | — | — | llamacpp | +93 % | 416 / 825 |
| 32 | 196 / 205 | 121 | — | 32.4 | 47.4 | 113 | 39.0 | — | — | llamacpp | +65 % | 1284 / 3126 |
| 128 | 189 / 189 | 0.000 (128 / 0) | — | 23.7 | 47.6 | 37.1 | 40.5 | — | — | mlx-serve | +297 % | 4652 / 25673 |

### tool_call

Tokens per second, all clients together. In brackets: failed requests / invalid answers, when there are any.

| clients | silica (rounds) | llamacpp | mlx-lm | mlx-openai-server | mlx-serve | ollama | omlx | vllm-mlx | vmlx | best other | silica vs best | first token p50, ms: silica / best other |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 62.5 / 62.7 | 41.2 | 0.000 (1 / 0) | 28.0 (0 / 1) | 37.6 | 38.7 | 24.9 | 0.000 (1 / 0) | 0.000 (1 / 0) | llamacpp | +52 % | 334 / 318 |
| 8 | 183 / 182 | 49.1 | — | 32.6 (0 / 8) | 42.1 | 40.8 | 26.4 | — | — | llamacpp | +272 % | 914 / 3391 |
| 32 | 212 / 207 | 52.9 | — | 38.0 (0 / 32) | 43.2 | 51.4 | 27.3 | — | — | llamacpp | +296 % | 2999 / 13034 |
| 128 | 133 / 132 | 0.000 (128 / 0) | — | 25.2 (0 / 128) | 42.1 | 10.5 | 27.3 | — | — | mlx-serve | +214 % | 16241 / 33498 |

## Other request types

### embed: silica vs llamacpp

| request | silica (rounds) | llamacpp | difference |
|---|---|---|---|
| short batch=1, texts/s | 92.7 / 88.6 | 67.4 | +34 % |
| short batch=32, texts/s | 382 / 378 | 86.0 | +342 % |
| short batch=256, texts/s | 388 / 388 | 85.5 | +354 % |
| short 8 clients x batch1, texts/s | 231 / 230 | 82.5 | +180 % |
| 512tok batch=1, texts/s | 9.25 / 9.31 | 8.34 | +11 % |
| 512tok batch=32, texts/s | 8.22 / 8.42 | 6.77 | +23 % |
| 512tok batch=256, texts/s | 8.51 / 8.53 | 6.79 | +26 % |
| 512tok 8 clients x batch1, texts/s | 8.51 / 8.36 | 6.59 | +28 % |

### rerank: silica vs llamacpp

| request | silica (rounds) | llamacpp | difference |
|---|---|---|---|
| 16 docs, pairs/s | 25.7 / 25.6 | 24.4 | +5 % |
| 64 docs, pairs/s | 20.6 / 20.7 | 19.7 | +5 % |

### stt: silica-whisper-ggml vs whispercpp

| request | silica-whisper-ggml (rounds) | whispercpp | difference |
|---|---|---|---|
| 10s, warm, s | 0.42 | 0.44 | +5 % |
| 10s, word error rate | 0.000 | 0.000 | — |
| 60s, warm, s | 1.55 | 1.72 | +11 % |
| 60s, word error rate | 0.010 | 0.010 | — |
| 10min, warm, s | 12.9 | 15.7 | +22 % |
| 10min, word error rate | 0.017 | 0.017 | — |

### stt: silica-whisper-mlx vs mlx-audio-whisper

| request | silica-whisper-mlx (rounds) | mlx-audio-whisper | difference |
|---|---|---|---|
| 10s, warm, s | 0.33 | 0.32 | -3 % |
| 10s, word error rate | 0.000 | 0.000 | — |
| 60s, warm, s | 1.22 | 3.12 | +156 % |
| 60s, word error rate | 0.010 | 0.036 | — |
| 10min, warm, s | 9.44 | 12.7 | +34 % |
| 10min, word error rate | 0.017 | 0.023 | — |

### stt: silica-parakeet vs mlx-audio-parakeet

| request | silica-parakeet (rounds) | mlx-audio-parakeet | difference |
|---|---|---|---|
| 10s, warm, s | 0.080 | 0.080 | +0 % |
| 10s, word error rate | 0.031 | 0.031 | — |
| 60s, warm, s | 0.43 | 0.45 | +5 % |
| 60s, word error rate | 0.010 | 0.015 | — |
| 10min, warm, s | 4.15 | 4.24 | +2 % |
| 10min, word error rate | 0.017 | 0.017 | — |

### switch: silica vs omlx

| request | silica (rounds) | omlx | difference |
|---|---|---|---|
| ->small, s | 0.54 | 1.21 | +123 % |
| ->qwen17, s | 1.91 | 1.20 | -37 % |
| ->qwen8, s | 0.84 | 2.31 | +173 % |
| ->vl, s | 2.10 | 2.93 | +40 % |
| all, median, s | 1.38 | 2.14 | +55 % |

### tts: silica vs mlx-audio

| request | silica (rounds) | mlx-audio | difference |
|---|---|---|---|
| word, first sound, s | 0.048 / 0.045 | 0.047 | +1 % |
| word, time per second of audio | 0.036 / 0.033 | 0.035 | +1 % |
| sentence, first sound, s | 0.12 / 0.12 | 0.13 | +4 % |
| sentence, time per second of audio | 0.026 / 0.026 | 0.027 | +4 % |
| paragraph, first sound, s | 0.088 / 0.088 | 0.52 | +491 % |
| paragraph, time per second of audio | 0.025 / 0.025 | 0.024 | -4 % |

### vision: silica vs llamacpp

| request | silica (rounds) | llamacpp | difference |
|---|---|---|---|
| 448px, first token, s | 0.42 / 0.34 | 0.52 | +36 % |
| 448px, tok/s | 105 / 108 | 69.7 | +53 % |
| 1024px, first token, s | 1.78 / 1.92 | 2.46 | +33 % |
| 1024px, tok/s | 94.3 / 93.5 | 74.0 | +27 % |
| 4 parallel 448px, first token p50, s | 1.23 / 1.33 | 1.91 | +49 % |
| 4 parallel 448px, all done, s | 6.25 / 6.66 | 8.21 | +27 % |
| 4 parallel 1024px, first token p50, s | 5.95 / 6.22 | 8.95 | +47 % |
| 4 parallel 1024px, all done, s | 12.5 / 13.0 | 15.5 | +22 % |

### vision: silica vs mlx-vlm

| request | silica (rounds) | mlx-vlm | difference |
|---|---|---|---|
| 448px, first token, s | 0.42 / 0.34 | 0.39 | +4 % |
| 448px, tok/s | 105 / 108 | 115 | -7 % |
| 1024px, first token, s | 1.78 / 1.92 | 2.32 | +25 % |
| 1024px, tok/s | 94.3 / 93.5 | 101 | -7 % |
| 4 parallel 448px, first token p50, s | 1.23 / 1.33 | 1.91 | +49 % |
| 4 parallel 448px, all done, s | 6.25 / 6.66 | 6.75 | +5 % |
| 4 parallel 1024px, first token p50, s | 5.95 / 6.22 | 9.20 | +51 % |
| 4 parallel 1024px, all done, s | 12.5 / 13.0 | 14.6 | +15 % |

