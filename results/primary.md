# Pre-registered primary comparisons (P1-P6)

Decision rule: a difference counts only if the 95% paired-bootstrap CI excludes 0. Everything not listed here is exploratory.

## ag_news (student: distilbert)

**P1 (H1) generators, R+S:**
  - G1 (qwen2.5:3b): acc 0.788; PGR -49%
  - G2 (llama3.2:3b): acc 0.822; PGR -3%; generator zero-shot acc 0.636
  - G3 (gemma3:4b): acc 0.814; PGR -14%
  - G4 (llama3.2:1b): acc 0.833; PGR 11%
  - G5 (qwen2.5:7b): acc 0.815; PGR -14%
-   G1 vs G2: -3.4 pts [95% CI -5.2, -1.6]; seed range -3.7..-3.1; detectable: **yes**
-   G1 vs G3: -2.5 pts [95% CI -4.4, -0.6]; seed range -3.3..-1.8; detectable: **yes**
-   G1 vs G4: -4.4 pts [95% CI -6.3, -2.5]; seed range -4.5..-4.4; detectable: **yes**
-   G1 vs G5: -2.6 pts [95% CI -4.0, -1.3]; seed range -3.2..-2.1; detectable: **yes**
-   G2 vs G3: +0.8 pts [95% CI -0.9, +2.6]; seed range +0.4..+1.3; detectable: no
-   G2 vs G4: -1.1 pts [95% CI -2.7, +0.6]; seed range -1.3..-0.8; detectable: no
-   G2 vs G5: +0.7 pts [95% CI -0.8, +2.1]; seed range -0.1..+1.6; detectable: no
-   G3 vs G4: -1.9 pts [95% CI -3.6, -0.2]; seed range -2.6..-1.2; detectable: **yes**
-   G3 vs G5: -0.1 pts [95% CI -1.6, +1.4]; seed range -1.4..+1.2; detectable: no
-   G4 vs G5: +1.8 pts [95% CI +0.2, +3.3]; seed range +1.2..+2.4; detectable: **yes**
**P2 (H2) few-shot vs zero-shot (G2, R+S):**
-   fewshot - zeroshot: -1.3 pts [95% CI -2.4, -0.2]; seed range -2.5..+0.0; detectable: **yes**
**P3 (H3) filtered vs size-matched random drop:**
-   G1 filtered - randomdrop: +0.1 pts [95% CI -1.0, +1.2]; seed range -1.0..+1.2; detectable: no
-   G2 filtered - randomdrop: +1.1 pts [95% CI -0.2, +2.3]; seed range +0.4..+1.7; detectable: no
-   G3 filtered - randomdrop: +2.7 pts [95% CI +1.1, +4.2]; seed range +0.9..+4.5; detectable: **yes**
-   G4 filtered - randomdrop: -0.1 pts [95% CI -1.3, +1.1]; seed range -0.4..+0.3; detectable: no
-   G5 filtered - randomdrop: +1.6 pts [95% CI +0.5, +2.8]; seed range +1.2..+2.1; detectable: **yes**
**P4 (H4) LLM synthetic vs shuffle/dropout augmentation (G2):**
-   R+S - R+aug500: -0.6 pts [95% CI -2.6, +1.6]; seed range -1.4..+0.3; detectable: no
**P5 (H5) gain over R (G2 few-shot), compare across tasks:**
-   ag_news: R+S - R: -0.3 pts [95% CI -2.4, +1.9]; seed range -0.5..+0.0; detectable: no
**P6 (H6) student vs the generator itself (G2):**
-   student R+S - LLM zeroshot: +18.6 pts [95% CI +15.7, +21.1]; seed range +18.2..+19.0; detectable: **yes**
-   student R+S - LLM fewshot: +43.0 pts [95% CI +39.5, +46.4]; seed range +42.6..+43.4; detectable: **yes**

## sst2 (student: distilbert)

**P1 (H1) generators, R+S:**
  - G1 (qwen2.5:3b): acc 0.820; PGR 52%
  - G2 (llama3.2:3b): acc 0.803; PGR 39%; generator zero-shot acc 0.904
  - G3 (gemma3:4b): acc 0.797; PGR 33%
  - G4 (llama3.2:1b): acc 0.796; PGR 32%
  - G5 (qwen2.5:7b): acc 0.805; PGR 39%
-   G1 vs G2: +1.7 pts [95% CI -0.3, +3.7]; seed range +1.4..+1.9; detectable: no
-   G1 vs G3: +2.3 pts [95% CI +0.5, +4.2]; seed range +2.1..+2.5; detectable: **yes**
-   G1 vs G4: +2.4 pts [95% CI +0.2, +4.6]; seed range +1.8..+3.0; detectable: **yes**
-   G1 vs G5: +1.5 pts [95% CI -0.0, +3.2]; seed range +0.6..+2.4; detectable: no
-   G2 vs G3: +0.6 pts [95% CI -1.0, +2.4]; seed range +0.1..+1.1; detectable: no
-   G2 vs G4: +0.7 pts [95% CI -1.0, +2.7]; seed range -0.1..+1.6; detectable: no
-   G2 vs G5: -0.2 pts [95% CI -2.1, +1.8]; seed range -1.4..+1.0; detectable: no
-   G3 vs G4: +0.1 pts [95% CI -2.0, +2.1]; seed range -0.2..+0.5; detectable: no
-   G3 vs G5: -0.8 pts [95% CI -2.4, +0.8]; seed range -1.5..-0.1; detectable: no
-   G4 vs G5: -0.9 pts [95% CI -3.1, +1.3]; seed range -1.3..-0.6; detectable: no
**P2 (H2) few-shot vs zero-shot (G2, R+S):**
-   fewshot - zeroshot: -0.1 pts [95% CI -1.8, +1.7]; seed range -1.0..+0.8; detectable: no
**P3 (H3) filtered vs size-matched random drop:**
-   G1 filtered - randomdrop: -1.6 pts [95% CI -3.6, +0.1]; seed range -1.8..-1.4; detectable: no
-   G2 filtered - randomdrop: -0.9 pts [95% CI -2.6, +0.8]; seed range -3.0..+1.3; detectable: no
-   G3 filtered - randomdrop: -0.9 pts [95% CI -2.6, +0.8]; seed range -1.6..-0.2; detectable: no
-   G4 filtered - randomdrop: +1.1 pts [95% CI -0.5, +2.8]; seed range -0.5..+2.6; detectable: no
-   G5 filtered - randomdrop: +1.0 pts [95% CI -0.6, +2.8]; seed range +0.2..+1.7; detectable: no
**P4 (H4) LLM synthetic vs shuffle/dropout augmentation (G2):**
-   R+S - R+aug500: +9.3 pts [95% CI +6.6, +12.0]; seed range +7.5..+11.2; detectable: **yes**
**P5 (H5) gain over R (G2 few-shot), compare across tasks:**
-   sst2: R+S - R: +4.8 pts [95% CI +2.5, +7.1]; seed range +4.4..+5.3; detectable: **yes**
**P6 (H6) student vs the generator itself (G2):**
-   student R+S - LLM zeroshot: -10.0 pts [95% CI -13.1, -6.9]; seed range -11.0..-9.1; detectable: **yes**
-   student R+S - LLM fewshot: +26.8 pts [95% CI +23.0, +30.8]; seed range +25.8..+27.8; detectable: **yes**
