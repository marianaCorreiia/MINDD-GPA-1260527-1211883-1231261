# Task 3 — Machine Learning: desenho, comparação e síntese

O código reproduzível está em [task3.ipynb](./task3.ipynb); os resultados são escritos em `task3_outputs/`. Todos os valores abaixo são de **validação** (4 folds trimestrais expansivos do protocolo da Task 1); o teste 2021-Q4 não foi usado. O boosting e a MLP podem variar ligeiramente entre máquinas (terceira casa decimal do MASE).

## 1. Modelos e estratégia

Três modelos com princípios diferentes, todos com **um modelo global por nível** e o horizonte `h` como atributo (estratégia direta):

- **Ridge** (linear regularizado): contagens em `log1p` e hora do dia como 24 indicadores, padronização ajustada só ao treino. `alpha ∈ {0,1; 10; 100}`.
- **HistGradientBoostingRegressor** (árvores): perda absoluta; prevê o **desvio face ao nível dos últimos 7 dias** (alvo e atributos de contagem relativos a esse nível), porque as árvores não extrapolam acima dos níveis vistos no treino. Três configurações de profundidade, iterações e regularização.
- **MLP** (rede neuronal com uma camada escondida de 16 ou 32 neurónios): mesmos atributos do Ridge, alvo relativo ao nível recente, regularização forte (`alpha` 10 ou 30) e 100 épocas.

O alvo é `log1p` (decisão da Task 2); a previsão volta à escala original por `expm1` e é limitada a zero. Os hiperparâmetros são escolhidos, em cada fold, por MAE nos **últimos 28 dias do treino**; depois o modelo é reajustado em todo o treino.

**Correções face à primeira versão.** A primeira versão tinha o Ridge com contagens brutas (relação mal especificada com o alvo em `log1p`) e a hora só como seno/cosseno, e o boosting com alvo absoluto (preso ao "teto" do treino). Mantêm-se no caderno como `Ridge (v1)` e `HistGradientBoosting (v1)`:

| Nível | Ridge (v1) | Ridge | Boosting (v1) | Boosting |
|---|---:|---:|---:|---:|
| Rede | 1,107 | 0,804 | 0,845 | 0,806 |
| Nanhu | 0,650 | 0,625 | 0,639 | 0,618 |
| Tongxiang | 1,016 | 0,818 | 0,814 | 0,804 |
| Xiuzhou | 0,990 | 0,895 | 0,918 | 0,847 |

## 2. Espaço de atributos e disponibilidade

Cada amostra é uma hora-alvo `t` do dia previsto (`h = 1…24`); os atributos respeitam a informação disponível na emissão à meia-noite.

| Grupo | Atributos | Disponibilidade |
|---|---|---|
| Histórico do nível | lags 24, 48, 72, 168 e 336 h; média da mesma hora (7 dias e 4 semanas); médias das 24 h e dos 7 dias anteriores; razão entre semanas | todos os lags ≥ 24 h |
| Outros níveis | lags 24 e 168 h; médias das 24 h e dos 7 dias anteriores | observações até T0−1 |
| Calendário | `h`, hora e dia da semana (seno/cosseno), fim de semana, feriado, dia de compensação, véspera e dia seguinte a feriado | determinístico |
| Meteorologia | temperatura, humidade e precipitação de D−1 e D−2 | `known_at ≤ emissão`, verificado linha a linha |

Um teste automático altera todos os valores a partir da emissão e confirma que os atributos de todos os níveis e horizontes não mudam. O número de postos ativos não foi incluído (não existe no artefacto horário).

## 3. Resultados principais (MASE médio dos 4 folds)

| Nível | MédiaHora-7d | Task 2 (selecionado) | Ridge | Boosting | MLP |
|---|---:|---:|---:|---:|---:|
| Rede | 0,825 | **0,774** | 0,804 | 0,806 | 0,793 |
| Nanhu | 0,639 | **0,616** | 0,625 | 0,618 | 0,621 |
| Tongxiang | 0,834 | **0,779** | 0,818 | 0,804 | 0,805 |
| Xiuzhou | 0,890 | **0,835** | 0,895 | 0,847 | 0,849 |

**Regra de seleção do protocolo** (MASE menor, ≥ 3 de 4 folds ganhos e IC 95% pareado abaixo de zero):

- face à MédiaHora-7d: cumprem a MLP nos 4 níveis, o boosting em Nanhu, Tongxiang e Xiuzhou, e o Ridge só em Nanhu;
- face ao modelo selecionado da Task 2: **nenhum modelo ML cumpre**. Em Nanhu há empate estatístico (IC do boosting e da MLP inclui zero); nos restantes níveis o estatístico é melhor por 0,012 a 0,025 de MASE.

## 4. Estratégias de treino e interpretação

- **Modelo global vs 24 modelos (um por hora):** o global é melhor em todos os níveis (boosting +0,004 a +0,021 de MASE com 24 modelos; Ridge +0,03 a +0,09) e muito mais barato.
- **Perda absoluta vs quadrática (boosting):** a absoluta é melhor em MASE, MAE e RMSE. Ambas subestimam a procura (L1: −0,35 a −0,9 sessões/hora).
- **Importância por permutação (fold F4):** o histórico do próprio nível domina (aumento do MAE de 35% a 157% ao baralhá-lo), seguido do horizonte/hora (8% a 65%); o calendário pesa pouco e a **meteorologia nada** (≈ 0%).
- **Ablação:** o boosting é robusto (variações < 0,015). O Ridge melhora sem meteorologia nos quatro níveis, sinal de que atributos com pouco sinal acrescentam ruído a um modelo linear.
- **Tipo de dia:** todos os modelos erram mais em feriados e sobretudo em vésperas; o calendário ajuda pouco (poucos exemplos de cada feriado em 2 anos).
- **Coerência:** nos modelos ML, a previsão da rede difere da soma dos distritos em 1,2 a 1,8 sessões/hora; convém reconciliar para uso operacional.

## 5. Conclusão

Os modelos ML, depois de corrigida a representação dos dados, **batem a referência de forma consistente (3% a 5% menos erro)**, com custo baixo (< 1 s de ajuste, ≈ 5 ms por previsão diária), mas **não superam os modelos estatísticos selecionados na Task 2**. Com ≈ 1,5 anos de treino e um sinal dominado pelo histórico e pelo perfil diário, os modelos que já representam nível e sazonalidade aproveitam melhor os dados. Os pontos fracos comuns são os picos (subestimados), os feriados e vésperas e a dependência da forma como os atributos são representados. Recomenda-se manter o estatístico selecionado por nível e testar uma combinação estatístico + ML antes da avaliação única no teste.

## Saídas em `task3_outputs/`

- `predictions_task3_ml.csv`, `predictions_task3_comparison.csv`: previsões (ML, baseline e Task 2);
- `predictions_task3_strategy.csv`, `predictions_task3_loss.csv`: previsões das experiências das secções 5 e 6;
- `summary_task3*.csv`, `peaks_task3_by_day.csv`, `paired_comparisons_task3.csv`: métricas, picos e comparações pareadas;
- `selection_rule_task3.csv`, `best_ml_by_level_task3.csv`: regra de seleção e melhor ML por nível;
- `permutation_importance_task3.csv`, `ablation_task3.csv`, `tuning_task3.csv`, `fit_times_task3.csv`, `task3_run_info.json`;
- `fig_task3_*.png`: figuras mostradas no caderno.
