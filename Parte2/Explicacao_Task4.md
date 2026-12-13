# Task 4 — RNN e comparação entre paradigmas

O código executável está em [task4.ipynb](./task4.ipynb). Executar depois das Tasks 1–3, com os dados horários, o protocolo e os resumos de validação já gerados.

## Protocolo e representação

- Emissão diária às 00:00; prevê as horas 1–24 do próprio dia.
- Janela histórica de 168 horas até T0−1, com `Network`, `Nanhu`, `Tongxiang` e `Xiuzhou`.
- `log1p` e normalização ajustada exclusivamente no treino de cada fold.
- Calendário determinístico para as próximas 24 horas: hora, dia da semana, fim de semana, feriado e dia útil de compensação.
- Sem meteorologia observada do dia previsto, pois não está disponível na emissão.
- Um modelo por arquitetura e nível; saída direta de 24 previsões, sem alimentar previsões intermédias como observações.
- Encoder recorrente de uma camada (LSTM ou GRU); cabeça densa combina o estado final com o calendário conhecido.
- Perda Huber no alvo `log1p` normalizado, AdamW, *gradient clipping* e *early stopping*.
- Seleção de dimensão oculta (16 ou 32) e época nos últimos 28 dias do treino de cada fold. O modelo selecionado é reajustado em todo o treino.
- MASE usa o período sazonal de 24 horas, conforme `protocol_task1.json`.

As validações F1–F4 são as únicas janelas usadas para seleção e comparação. A janela final de teste (2021-Q4) não é usada no treino ou na avaliação. A cada emissão, a sequência termina na hora anterior; as variáveis de calendário futuras são conhecidas antecipadamente. A normalização da afinação interna usa apenas a parte inicial do treino, sem estatísticas dos 28 dias de validação interna.

## Execução

Selecionar o kernel **Python (mindd, PyTorch)** e executar todas as células por ordem. O caderno procura `protocol_task1.json` na pasta atual e nas pastas ascendentes; também aceita `MINDD_PART2` com o caminho da pasta `Parte2`. Usa MPS quando disponível, depois CUDA, e por fim CPU.

São necessárias as dependências em [requirements.txt](./requirements.txt). Para reproduzir a comparação entre paradigmas, executar primeiro [task3.ipynb](./task3.ipynb), que fornece os resumos de validação por fold e horizonte.

## Análises de convergência e de compromissos

Além da comparação de desempenho, o caderno inclui (sem voltar a treinar, a partir dos artefactos gravados):

- **Convergência de todos os treinos** (2 arquiteturas × 4 níveis × 4 folds): a GRU atingiu o limite de 25 épocas em 7 dos 16 treinos, e a dimensão oculta 32 (o máximo da grelha) foi escolhida em 20 dos 32. A GRU está provavelmente sub-treinada; a LSTM pára cedo.
- **Dados vs parâmetros:** cada fold tem só 183 a 456 exemplos diários para redes com 14 a 19 mil parâmetros (cerca de 30 a 105 parâmetros por exemplo), o que explica o desempenho inferior e a instabilidade. Uma segunda execução noutro computador deu GRU/Rede com MASE 1,07 em vez de 0,931.
- **Compromissos entre paradigmas:** MASE médio estatístico 0,751 < ML 0,766 < MédiaHora-7d 0,797 < RNN 0,917. Mais complexidade não trouxe mais precisão; o custo de ajuste não acompanha a complexidade (o SARIMAX de Xiuzhou é o mais lento). Tabela qualitativa de precisão, estabilidade, custo, interpretabilidade e dados necessários.

## Figuras e artefactos

O caderno mostra:

1. cronologia dos folds e do teste reservado;
2. procura horária, perfis diários e mapa hora × dia da semana;
3. representação da entrada sequencial e diagrama da arquitetura;
4. erro por horizonte e nível, comparação entre paradigmas e estabilidade entre folds;
5. exemplo de previsão de 24 horas, curvas de convergência e coerência entre rede e soma dos distritos.

Os resultados são escritos em `task4_outputs/`:

- `predictions_task4.csv`
- `summary_task4_by_fold.csv`, `summary_task4_by_horizon.csv`, `summary_task4_cv.csv`
- `tuning_task4.csv`, `training_history_task4.csv`, `fit_times_task4.csv`
- `comparison_task4_validation.csv`, `synthesis_task4_validation.csv`
- `coherence_task4_by_fold.csv`, `coherence_task4_summary.csv`
- `tradeoffs_task4_validation.csv` (compromissos entre paradigmas)
- `fig_task4_*.png` (protocolo temporal, perfis, arquitetura, horizontes,
  comparação entre paradigmas, previsão-exemplo, convergência (incluindo `fig_task4_convergence_all.png`), estabilidade e coerência espacial)

O melhor resultado na validação não determina automaticamente o modelo final. A recomendação deve ponderar precisão, consistência temporal, horizonte, custo computacional e interpretabilidade. A avaliação final no teste só deve ocorrer depois de congeladas as escolhas do projeto.
