# Parte 2 — Explicação consolidada (Tasks 1 a 5)

Documento único que resume o projeto de ponta a ponta. O detalhe de cada Task está em [Explicacao_Task2.md](./Explicacao_Task2.md), [Explicacao_Task3.md](./Explicacao_Task3.md), [Explicacao_Task4.md](./Explicacao_Task4.md) e [Explicacao_Task5.md](./Explicacao_Task5.md); a forma de executar está em [README_Parte2.md](./README_Parte2.md).

## 1. Pergunta e visão geral

> Em que medida o histórico de carregamentos, os padrões temporais e outra informação relevante permitem prever com exatidão a procura horária das próximas 24 horas, ao nível da rede e dos distritos?

**Resposta curta.** Prevê-se bem o volume e a forma de cada dia, e de forma consistente melhor do que as referências simples, mas não os picos nem os dias excecionais. No teste independente (2021-Q4), a solução final fica **6% a 9% abaixo do erro da média da mesma hora nos últimos 7 dias** (MédiaHora-7d). A vantagem é real, mas modesta, e em Nanhu não é estatisticamente nítida.

| Task | Tema | Resultado principal |
|---|---|---|
| 1 | Dados, protocolo, referências | Série horária completa e protocolo fixado antes dos modelos |
| 2 | Modelos estatísticos | Batem a referência em todos os níveis (MASE 0,751 contra 0,797) |
| 3 | Machine Learning | Batem a referência (0,766), mas não o estatístico |
| 4 | RNN (LSTM, GRU) | Ficam atrás da referência (0,917); poucos dados |
| 5 | Otimização, seleção, teste | Solução final = estatístico da Task 2; teste confirma a vantagem |

*(MASE médio dos 4 folds de validação; menor é melhor.)*

## 2. Task 1 — Dados e protocolo

- **Série:** sessões de carregamento iniciadas por hora, 2020-01-01 a 2021-12-31 (17 544 horas), hora local da China (UTC+8). **Rede** = soma dos 3 distritos (Nanhu, Tongxiang, Xiuzhou). Horas sem sessões contam como procura zero (não se exclui falha de recolha).
- **Emissão:** diária às 00:00; prevê as 24 horas do próprio dia (h = 1…24), só com informação até às 23:00 do dia anterior mais calendário conhecido.
- **Folds de validação** (janela expansiva): F1 = 2020-Q4, F2 = 2021-Q1, F3 = 2021-Q2, F4 = 2021-Q3. **Teste:** 2021-10-01 a 2021-12-31.
- **Métricas:** MAE, RMSE e **MASE** com período sazonal de 24 h (MAE do modelo ÷ MAE do *seasonal naïve* de 24 h no treino; abaixo de 1 bate "repetir o dia anterior"); erro do pico.
- **Referência a bater:** MédiaHora-7d. Há também Naive, SNaive-24, SNaive-168 e MédiaHora-4sem.
- **Regra de seleção:** MASE médio menor, melhor em ≥ 3 de 4 folds e IC 95% da diferença pareada de MASE diário abaixo de zero.
- **Pontos de atenção:** interrupções de registo em Nanhu (2021-09-28 e 2021-12-13), COVID-19 no início de 2020, só 7 dias de feriado no teste.

## 3. Task 2 — Modelos estatísticos

Motor de avaliação comum sem fuga de informação (o `predict` só recebe a série cortada na emissão). Parâmetros estimados uma vez por fold; o estado atualiza-se todos os dias sem reestimar.

- **Decisões transversais:** transformação `log1p` (o erro cresce com o nível), treino desde 2020-04-01 (exclui o colapso COVID) e previsão em **mediana**.
- **ETS(A,N,A), m = 24:** o melhor ETS; a tendência horária é nula.
- **SARIMA** com diferenciação sazonal D = 24 e MA sazonal Q = 1: todo o ganho vem do MA sazonal.
- **SARIMAX** com calendário: só ajuda de forma clara em Xiuzhou.
- **Não funcionou:** ciclo semanal (ETS m = 168, MSTL, SARIMA D = 168, dupla diferenciação) e meteorologia (nem com o oráculo do próprio dia).

| MASE (validação) | Rede | Nanhu | Tongxiang | Xiuzhou |
|---|---|---|---|---|
| MédiaHora-7d | 0,825 | 0,639 | 0,834 | 0,890 |
| **Selecionado Task 2** | **0,774** (SARIMA) | **0,616** (ETS) | **0,779** (SARIMA) | **0,835** (SARIMAX cal.) |

Limitações: picos achatados pela previsão em mediana, feriados difíceis, mudanças de nível súbitas em Nanhu (setembro de 2021).

## 4. Task 3 — Machine Learning

Três modelos globais por nível, com o horizonte `h` como atributo: **Ridge**, **HistGradientBoosting** (prevê o desvio face ao nível dos últimos 7 dias) e **MLP**. Atributos: lags ≥ 24 h do próprio nível e dos outros, calendário, meteorologia D−1/D−2 (verificada linha a linha contra fugas). Hiperparâmetros escolhidos nos últimos 28 dias de cada treino.

| MASE (validação) | Rede | Nanhu | Tongxiang | Xiuzhou |
|---|---|---|---|---|
| MédiaHora-7d | 0,825 | 0,639 | 0,834 | 0,890 |
| Ridge | 0,804 | 0,625 | 0,818 | 0,895 |
| Boosting | 0,806 | 0,618 | 0,804 | 0,847 |
| MLP | 0,793 | 0,621 | 0,805 | 0,849 |
| Selecionado Task 2 | **0,774** | **0,616** | **0,779** | **0,835** |

- A representação importa: a primeira versão do Ridge e do boosting era claramente pior (por exemplo Ridge na Rede 1,107 → 0,804).
- Nenhum ML cumpre a regra face ao estatístico; em Nanhu há empate estatístico.
- Modelo global é melhor e mais barato do que 24 modelos (um por hora).
- Importância por permutação: o histórico do próprio nível domina; o calendário pesa pouco e a meteorologia nada.

## 5. Task 4 — RNN e comparação entre paradigmas

LSTM e GRU de uma camada, janela de 168 h com os 4 níveis, calendário futuro, saída direta de 24 valores, perda Huber, AdamW, *early stopping*; dimensão oculta (16/32) e épocas escolhidas nos últimos 28 dias do treino.

- **Resultado:** MASE médio estatístico 0,751 < ML 0,766 < MédiaHora-7d 0,797 < **RNN 0,917**.
- **Porquê:** só 183 a 456 exemplos diários por fold para redes com 14–19 mil parâmetros; a GRU atinge o limite de 25 épocas em 7 de 16 treinos; os resultados mudam entre máquinas (GRU/Rede 0,931 contra 1,07).
- **Conclusão:** mais complexidade não trouxe mais precisão; o custo não acompanha a complexidade.

## 6. Task 5 — Otimização, seleção e teste final

**Otimização.** Só do boosting e da MLP (grelha de 4 configurações), com ganhos de MASE ≤ 0,003. Os estatísticos e as RNN não se voltam a afinar (aumentaria o otimismo de seleção, e as RNN estão limitadas pelos dados).

**Seleção congelada** em `frozen_selection.json` antes de ler o teste (o caderno pára se a seleção recalculada diferir): **SARIMA na Rede e em Tongxiang, ETS em Nanhu, SARIMAX com calendário em Xiuzhou.** Nenhum ML cumpriu a regra.

**Teste final (2021-Q4, avaliado uma vez), MASE:**

| Nível | Solução final | MédiaHora-7d | Melhoria |
|---|---:|---:|---:|
| Rede | 0,843 | 0,926 | 9% |
| Nanhu | 0,835 | 0,887 | 6% |
| Tongxiang | 0,803 | 0,851 | 6% |
| Xiuzhou | 0,949 | 1,012 | 6% |

Os erros no teste são maiores do que na validação (Rede 0,774 → 0,843): semana do Dia Nacional, quebras de capacidade em Nanhu e procura em crescimento. A regra prudente fez sentido: em Nanhu o boosting estava empatado na validação, mas no teste o ETS foi claramente melhor (0,835 contra 0,963).

**Diagnóstico.**
- O erro é maior nas horas de mais procura (h13–h18).
- Os picos são subestimados: o pico diário da Rede fica mais de 10% abaixo do real em 61% dos dias.
- A semana do Dia Nacional é a mais difícil (MASE 0,95–1,22). O dia de compensação é um único dia, sem valor estatístico.
- O volume diário da Rede é bem previsto (−1,4%).
- A Rede fica em média 1,4 sessões/h acima da soma dos distritos (previsões incoerentes).

### Melhorias pós-teste (secção 4.5 do caderno)

O teste já tinha sido lido, por isso a solução congelada continua a oficial. Cada variante foi escolhida só na validação e mostrada no teste como análise **descritiva** (IC95% por *bootstrap* de blocos de 7 dias, pareado).

| Melhoria | Resultado no teste | Conclusão |
|---|---|---|
| Reconciliação OLS (Rede = soma dos distritos) | Rede 0,843 → 0,844; Nanhu 0,835 → 0,838; Tongxiang 0,803 → 0,796; Xiuzhou 0,949 → 0,941 | Coerência exata sem perda de exatidão |
| Combinação estatístico + ML | Só Nanhu cumpriu a regra; no teste piorou (0,835 → 0,874) | Sem ganho robusto; não adotar |
| Picos: mediana × margem calibrada | Cobre 96–99% dos picos (mediana: 1–26%) | Funciona, mas com capacidade 1,25× (Rede) a 1,83× (Nanhu) o pico real |
| Picos: quantil 90% do boosting | Cobre 34–78% | Subcobre; sozinho não chega |
| Reajuste mensal dos parâmetros | Diferenças de MASE ≤ 0,001; IC inclui 0 | Sem ganho mensurável |
| IC95% das comparações | Bate SNaive-24 e MLP em todos os níveis; bate a MédiaHora-7d na Rede, Tongxiang e Xiuzhou, mas não de forma nítida em Nanhu ([−0,118; +0,001]) | Vantagem real, mas modesta |

## 7. Que informação ajudou

| Fonte | Contributo |
|---|---|
| Histórico recente da procura | Quase toda a capacidade de previsão (nível recente e perfil da mesma hora) |
| Padrão diário | Essencial (sazonalidade de 24 h muito forte) |
| Padrão semanal | Pouco; modelá-lo explicitamente não ajudou |
| Calendário | Ajuda pontual (Xiuzhou, dias de compensação); feriados continuam difíceis |
| Meteorologia (dias anteriores) | Nada, em todas as Tasks |

## 8. Limitações e honestidade sobre o teste

- Só dois anos de dados, um com o choque da COVID-19; 4 folds trimestrais e um único trimestre de teste (92 dias, 7 de feriado).
- Os mesmos folds de validação foram reutilizados nas Tasks 2 a 5 (otimismo de seleção).
- **Independência do teste:** a Task 5 congela as escolhas antes de ler os alvos do teste, mas a exploração da Task 1 já mostrou a interrupção de registos de 2021-12-13, dentro do teste. Não se deve afirmar que o teste esteve totalmente oculto durante o projeto.
- Previsões pontuais; os intervalos de previsão do SARIMA só existem na Task 2, em validação. A Task 5 acrescenta apenas a margem de pico.
- Não foi feito: RNN com exemplos horários e várias sementes, nova afinação dos estatísticos, MLP com mais épocas, meteorologia prevista, número de postos ativos.

## 9. Recomendações

1. Usar o **estatístico por nível** (ETS em Nanhu, SARIMA na Rede e Tongxiang, SARIMAX com calendário em Xiuzhou), com atualização diária do estado. É barato e interpretável.
2. **Reconciliar** a Rede com os distritos (OLS) antes de usar os totais.
3. Para dimensionar **picos**, usar a mediana com margem calibrada (aceitando o excesso de capacidade).
4. Integrar informação operacional (postos ativos, calendário de eventos) e previsões meteorológicas reais.
5. Confirmar a reconciliação e a margem de pico, e testar combinações e RNN horárias com várias sementes, **num novo período independente**.

## 10. Estrutura do repositório

| Pasta ou ficheiro | Conteúdo |
|---|---|
| `task1.ipynb` | Task 1 (Parte I) e Task 2 (Parte II) |
| `task3.ipynb`, `task4.ipynb`, `task5.ipynb` | Tasks 3, 4 e 5 (tudo em notebooks) |
| `hourly_series_task1.csv`, `daily_weather_task1.csv`, `protocol_task1.json` | Artefactos da Task 1 |
| `task2_outputs/` … `task5_outputs/` | Resultados de cada Task |
| `Explicacao_Task2..5.md` | Detalhe por Task |
| `Guia_Apresentacao_Projeto2.md` | Guia de apresentação e perguntas prováveis |

Ordem de execução: Task 1 → 2 → 3 → 4 → 5 (a Task 5 precisa das saídas das Tasks 2 e 3; ~25 min).

## 11. Declaração de utilização de IA

O enunciado exige declarar o uso de ferramentas de IA. A revisão crítica da Parte 2, as extensões da secção 4.5 da Task 5 (células novas de `task5.ipynb`) e as correções de documentação associadas foram feitas com apoio de um assistente de IA (GitHub Copilot, no VS Code) e verificadas por execução do caderno. **O grupo deve completar esta declaração** com o restante uso de IA no projeto.
