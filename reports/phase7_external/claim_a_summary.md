# Task 2 -- CLAIM A verdict: docking-machinery generalization

n=232 scorable external nanobody-antigen complexes (Task 0's cluster representatives that survived scorability filtering).

| bucket | n | mean PR-AUC A8 | mean PR-AUC A9 | mean prec@k A8 | mean prec@k A9 | mean DockQ-style A8 | mean DockQ-style A9 | A9 wins | sign-test p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL scorable complexes | 232 | 0.1247 | 0.1403 | 0.0960 | 0.1175 | 0.0125 | 0.0108 | 137/232 | 0.0070 |
| training-distance = far | 116 | 0.1242 | 0.1408 | 0.1022 | 0.1253 | 0.0115 | 0.0090 | 67/116 | 0.1141 |
| training-distance = near | 116 | 0.1252 | 0.1398 | 0.0898 | 0.1096 | 0.0134 | 0.0127 | 70/116 | 0.0323 |
| antigen-novelty = novel | 116 | 0.1156 | 0.1483 | 0.0773 | 0.1202 | 0.0118 | 0.0106 | 72/116 | 0.0118 |
| antigen-novelty = common | 116 | 0.1338 | 0.1324 | 0.1147 | 0.1147 | 0.0131 | 0.0110 | 65/116 | 0.2273 |
