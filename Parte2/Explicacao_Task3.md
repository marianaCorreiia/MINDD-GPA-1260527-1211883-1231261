# Task 3 — Machine Learning: desenho e comparação inicial

Este documento cobre os dois primeiros pontos da Task 3: **seleção/desenho dos modelos e atributos** e **implementação com comparação em validação**. O código reproduzível está em [task3.ipynb](./task3.ipynb); os resultados são escritos em `task3_outputs/`.

## 1. Modelos e estratégia

Foram implementados dois modelos com pressupostos diferentes:

- **Ridge**: referência linear regularizada. `StandardScaler` e modelo são ajustados apenas com o treino disponível.
- **HistGradientBoostingRegressor**: modelo não linear por árvores, com perda absoluta no espaço `log1p`, folhas limitadas e regularização L2.

Para cada nível e fold, um modelo global recebe o horizonte `h` como atributo. Em cada fold, os parâmetros são escolhidos por MAE na escala original nos últimos 28 dias do treino; depois o modelo é reajustado em todo o treino do fold. A grelha é `alpha ∈ {0.1, 10, 100}` para Ridge e três configurações moderadas de profundidade, iterações e regularização para boosting. Ridge minimiza erro quadrático no espaço `log1p`; a escolha de `alpha` é feita por MAE na escala original. A lista completa e a escolha de cada fold ficam em `task3_outputs/tuning_task3.csv`. O conjunto de validação externo não participa na afinação. Os alvos usam `log1p`; a previsão regressa à escala original por `expm1` e é limitada a zero.

## 2. Espaço de atributos e disponibilidade

Cada amostra representa uma hora-alvo `t` dentro do dia previsto. O horizonte é `h = 1…24`; os atributos são calculados relativamente à hora-alvo, respeitando a informação disponível na emissão à meia-noite.

| Grupo | Atributos implementados | Disponibilidade |
|---|---|---|
| Histórico do nível | Lags 24, 48, 72, 168 e 336 h; média da mesma hora nos últimos 7 dias e nas últimas 4 semanas; média das 24 h e dos 7 dias anteriores; média dos 7 dias precedentes e razão entre as duas médias semanais | Todos os lags são ≥ 24 h e, portanto, conhecidos para todos os horizontes |
| Outros níveis | Lags 24 e 168 h; médias das 24 h e dos 7 dias anteriores | Observações históricas até T0−1 |
| Calendário | Horizonte, hora e dia da semana em seno/cosseno, fim de semana, feriado, dia útil de compensação, véspera e dia seguinte a feriado | Determinístico e conhecido para o dia previsto |
| Meteorologia | Temperatura, humidade relativa e precipitação de D−1 e D−2; média dos distritos para a Rede | `known_at` verificado contra a emissão; não se usa meteorologia do próprio dia D |

O número de postos ativos não foi incluído: não existe essa variável no artefacto horário versionado. A inclusão de outra fonte de capacidade deve ser tratada como uma extensão, não inferida das contagens.

## 3. Validação e comparação

O caderno lê o protocolo da Task 1 e mantém os quatro folds trimestrais expansivos. Em cada fold, só são usados exemplos de treino a partir de 2020-04-01 e anteriores ao primeiro dia de validação. A escala MASE usa o seasonal-naïve de 24 h no treino regular, como na Task 2. MAE e RMSE são agrupados sobre todas as horas; MASE é a média dos quatro valores por fold. Comparam-se os modelos com a MédiaHora-7d e com o modelo estatístico selecionado por nível na Task 2. O caderno altera os valores observados desde a emissão e confirma que os atributos de todos os horizontes permanecem iguais. O último bloco avaliado é 2021-Q3; o teste 2021-Q4 não é previsto nem usado para seleção.

Resultados numéricos e tempos de execução são produzidos ao executar o caderno `task3.ipynb`:

```bash
jupyter nbconvert --to notebook --execute task3.ipynb --inplace
```

O caderno cria:

- `task3_outputs/predictions_task3_ml.csv`: previsões dos dois modelos ML por hora e origem;
- `task3_outputs/predictions_task3_comparison.csv`: previsões ML, baseline e selecionados da Task 2;
- `task3_outputs/summary_task3_by_fold.csv`, `summary_task3.csv` e `summary_task3_by_horizon.csv`: métricas por fold, globais e por horizonte;
- `task3_outputs/peaks_task3_by_day.csv`: acerto da hora de pico (±1 h) e erro absoluto do valor de pico;
- `task3_outputs/paired_comparisons_task3.csv`: diferenças pareadas de MASE diário, IC bootstrap por blocos de 7 dias e folds ganhos;
- `task3_outputs/tuning_task3.csv` e `ablation_task3.csv`: afinação temporal interna e ablações de atributos;
- `task3_outputs/fit_times_task3.csv`: ajuste, afinação e previsão por origem (uma chamada com as 24 horas);
- `task3_outputs/task3_run_info.json`: configurações, atributos e salvaguardas usadas;
- `task3_outputs/fig_task3_*.png`: gráficos de MASE por nível e por horizonte, diferenças pareadas com IC, ablação e uma semana de previsões (também mostrados no caderno).

## 4. Leitura dos resultados

A tabela mostra MASE médio dos quatro folds. MAE/RMSE globais e por horizonte são agrupados sobre todas as horas, como na Task 2.

| Nível | MédiaHora-7d | Modelo selecionado Task 2 | Ridge | HistGradientBoosting |
|---|---:|---:|---:|---:|
| Rede | 0,825 | **0,774** | 1,107 | 0,845 |
| Nanhu | 0,639 | **0,616** | 0,650 | 0,639 |
| Tongxiang | 0,834 | **0,779** | 1,016 | 0,814 |
| Xiuzhou | 0,890 | **0,835** | 0,990 | 0,918 |

Os IC seguintes são individuais (não corrigidos por comparações múltiplas); valores de Δ negativos favorecem boosting.

| Nível | Δ vs MédiaHora-7d (IC 95%) | Folds ganhos | Δ vs selecionado Task 2 (IC 95%) |
|---|---:|---:|---:|
| Rede | +0,020 [−0,012; 0,046] | 2/4 | +0,071 [0,047; 0,092] |
| Nanhu | +0,0005 [−0,013; 0,013] | 2/4 | +0,022 [0,011; 0,035] |
| Tongxiang | **−0,020 [−0,037; −0,005]** | 3/4 | +0,035 [0,025; 0,047] |
| Xiuzhou | +0,029 [−0,004; 0,058] | 2/4 | +0,084 [0,055; 0,111] |

O boosting melhora a MédiaHora-7d em Tongxiang, com IC que exclui zero e vitória em 3/4 folds, mas continua atrás do SARIMA selecionado. Nos restantes níveis, não há evidência de melhoria face à baseline; Ridge também não supera os modelos selecionados. Portanto, **os modelos Task 2 continuam a ser a melhor escolha**. As comparações são exploratórias e os IC não têm correção de multiplicidade.

### Ablação do boosting

| Nível | Completo | Sem calendário | Sem agregados | Sem meteorologia |
|---|---:|---:|---:|---:|
| Rede | 0,845 | 0,846 | **0,806** | 0,849 |
| Nanhu | 0,639 | 0,640 | **0,634** | 0,640 |
| Tongxiang | 0,814 | 0,812 | **0,803** | 0,814 |
| Xiuzhou | 0,918 | 0,910 | **0,896** | 0,918 |

Remover os atributos dos outros níveis melhora o MASE nos quatro casos; estes agregados parecem acrescentar ruído nesta configuração. Remover meteorologia quase não altera o resultado. A ablação usa os parâmetros selecionados com o conjunto completo de atributos, por isso mede o efeito condicional do grupo, não uma nova seleção otimizada.

### Picos, horizontes e custo

As métricas por horizonte estão em `summary_task3_by_horizon.csv`. A taxa de acerto do pico do boosting foi 47,4% na Rede, 45,8% em Nanhu, 43,6% em Tongxiang e 38,6% em Xiuzhou; o erro absoluto do valor de pico foi, respetivamente, 12,04; 3,80; 7,16; e 10,19 sessões. O boosting não melhora o valor de pico face ao modelo estatístico selecionado em três dos quatro níveis (Nanhu é a exceção).

Medido com uma chamada de previsão por origem (24 horas), o boosting demora em média 4,62 ms por origem e 0,50 s por ajuste; Ridge demora 0,39 ms e 0,002 s. A afinação interna acrescenta em média 1,98 s por combinação fold/nível para boosting e 0,04 s para Ridge.

Os modelos ML estimam a relação entre procura recente, calendário, horizonte e níveis correlacionados. Ridge oferece simplicidade e regularização; boosting permite relações não lineares e interações sem as especificar manualmente. Os custos são um ajuste por fold e nível, mais elevados que ETS; por outro lado, a previsão para um dia consiste em construir 24 linhas de atributos e fazer uma única chamada por nível/modelo.

O protocolo disponível contém apenas quatro trimestres de validação e uma mudança de capacidade em Nanhu perto do fim do desenvolvimento. A seleção de hiperparâmetros e qualquer conclusão sobre o teste têm de permanecer separadas. A comparação aqui é de validação e não autoriza afirmar desempenho no teste.
