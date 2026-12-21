| Run | tok/s (seed mean ± SD) | Graph ms/forward | P50 / P95 latency (s) | Prompt hit % | KV MiB | Peak allocated GiB | NaN positions |
|---|---:|---:|---:|---:|---:|---:|---:|
| gsm8k-c4-contiguous | 1173.0 ± 19.4 | 34.99 | 0.433 / 0.595 | 0.0 | 4400 | 54.34 | 0 |
| gsm8k-c4-paged | 1136.7 ± 19.5 | 36.10 | 0.446 / 0.615 | 0.0 | 4400 | 54.34 | 0 |
| gsm8k-c4-warm | 1828.3 ± 49.8 | 36.94 | 0.265 / 0.427 | 92.7 | 4400 | 54.34 | 0 |
| gsm8k256-c4-cold | 1760.6 ± 34.3 | 37.08 | 0.267 / 0.474 | 91.2 | 4400 | 54.34 | 0 |
| gsm8k256-c4-contiguous | 1160.7 ± 18.2 | 35.21 | 0.433 / 0.627 | 0.0 | 4400 | 54.34 | 0 |
| gsm8k256-c4-paged | 1122.9 ± 17.5 | 36.39 | 0.447 / 0.647 | 0.0 | 4400 | 54.34 | 0 |
| gsm8k256-c4-small48-paged | 865.5 ± 9.6 | 35.46 | 0.437 / 0.624 | 0.0 | 2640 | 52.62 | 0 |
| gsm8k256-c4-small48-warm | 1783.5 ± 36.1 | 37.19 | 0.265 / 0.471 | 92.7 | 2640 | 52.62 | 0 |
| gsm8k256-c4-warm | 1785.5 ± 35.0 | 37.22 | 0.265 / 0.470 | 92.7 | 4400 | 54.34 | 0 |
| p0-c4-paged | 5983.8 ± 428.5 | 30.64 | 0.161 / 0.235 | 0.0 | 4400 | 54.34 | 0 |
| p0-c4-warm | 5976.6 ± 405.9 | 30.67 | 0.161 / 0.236 | 0.0 | 4400 | 54.34 | 0 |
| p2048-c1-paged | 1215.4 ± 78.6 | 14.91 | 0.197 / 0.285 | 0.0 | 1760 | 49.57 | 0 |
| p2048-c1-warm | 2493.1 ± 316.3 | 16.89 | 0.090 / 0.178 | 98.8 | 1760 | 49.57 | 0 |
| p2048-c2-paged | 1926.6 ± 113.8 | 19.80 | 0.254 / 0.305 | 0.0 | 2640 | 51.16 | 0 |
| p2048-c2-warm | 4137.2 ± 433.8 | 22.98 | 0.116 / 0.162 | 98.8 | 2640 | 51.16 | 0 |
| p2048-c4-cold | 4648.0 ± 63.9 | 32.86 | 0.195 / 0.359 | 86.4 | 4400 | 54.34 | 0 |
| p2048-c4-contiguous | 2585.6 ± 53.1 | 28.96 | 0.383 / 0.471 | 0.0 | 4400 | 54.34 | 0 |
| p2048-c4-paged | 2475.9 ± 48.1 | 30.20 | 0.400 / 0.490 | 0.0 | 4400 | 54.34 | 0 |
| p2048-c4-small-cold | 4254.4 ± 117.8 | 30.90 | 0.205 / 0.318 | 95.7 | 1100 | 51.12 | 0 |
| p2048-c4-small-paged | 1223.7 ± 47.9 | 14.91 | 0.198 / 0.244 | 0.0 | 1100 | 51.11 | 0 |
| p2048-c4-small-warm | 4565.1 ± 259.0 | 35.40 | 0.202 / 0.331 | 98.8 | 1100 | 51.12 | 0 |
| p2048-c4-unique-cold | 1289.9 ± 47.0 | 31.49 | 0.537 / 1.709 | 0.0 | 4400 | 54.34 | 0 |
| p2048-c4-unique-paged | 1290.2 ± 47.4 | 31.49 | 0.537 / 1.709 | 0.0 | 4400 | 54.34 | 0 |
| p2048-c4-warm | 5180.8 ± 77.3 | 34.76 | 0.183 / 0.268 | 98.8 | 4400 | 54.34 | 0 |
| p512-c4-paged | 4299.8 ± 501.0 | 30.95 | 0.226 / 0.308 | 0.0 | 4400 | 54.34 | 0 |
| p512-c4-warm | 5707.1 ± 715.7 | 31.74 | 0.167 / 0.240 | 95.2 | 4400 | 54.34 | 0 |

Token and denoise-step identity against matching paged/no-reuse runs:

- gsm8k-c4-contiguous: 192/192 token-identical; 192/192 step-identical.
- gsm8k-c4-warm: 189/192 token-identical; 188/192 step-identical.
- gsm8k256-c4-cold: 766/768 token-identical; 767/768 step-identical.
- gsm8k256-c4-contiguous: 768/768 token-identical; 768/768 step-identical.
- gsm8k256-c4-small48-warm: 764/768 token-identical; 765/768 step-identical.
- gsm8k256-c4-warm: 766/768 token-identical; 767/768 step-identical.
- p0-c4-warm: 288/288 token-identical; 288/288 step-identical.
- p2048-c1-warm: 144/144 token-identical; 144/144 step-identical.
- p2048-c2-warm: 144/144 token-identical; 144/144 step-identical.
- p2048-c4-cold: 288/288 token-identical; 288/288 step-identical.
- p2048-c4-contiguous: 288/288 token-identical; 288/288 step-identical.
- p2048-c4-small-cold: 132/288 token-identical; 96/288 step-identical.
- p2048-c4-small-warm: 129/288 token-identical; 90/288 step-identical.
- p2048-c4-unique-cold: 288/288 token-identical; 288/288 step-identical.
- p2048-c4-warm: 288/288 token-identical; 288/288 step-identical.
- p512-c4-warm: 288/288 token-identical; 288/288 step-identical.
