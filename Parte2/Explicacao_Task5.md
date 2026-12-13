# Task 5 — Otimização, seleção e avaliação final

O código está em [task5.ipynb](./task5.ipynb), e os resultados ficam em `task5_outputs/`. Executar a partir da pasta `Parte2`, depois das Tasks 1–3.

## 1. Otimização e seleção (só com dados de desenvolvimento)

- **O que se otimiza:** o boosting e a MLP da Task 3. Ficaram perto do estatístico na validação e eram os modelos com hiperparâmetros menos explorados. A pesquisa usa uma grelha de 4 configurações por modelo, que inclui as da Task 3. A escolha é feita pelo MAE nos últimos 28 dias de cada treino e avaliada no fold seguinte.
- **O que não se otimiza, e porquê:**
  - **Modelos estatísticos:** a configuração já foi escolhida na Task 2 (janela, transformação, ordens por AICc e validação, exógenas). Voltar a afiná-los nos mesmos folds só aumentaria o otimismo de seleção.
  - **RNN:** ficaram atrás da referência e estão limitadas pela quantidade de dados.
- **Ganhos da otimização:** mínimos, no máximo 0,003 de MASE.
- **Regra de seleção (protocolo da Task 1):** o ML só substitui o estatístico se tiver MASE médio menor, ganhar em pelo menos 3 de 4 folds e tiver o IC 95% pareado abaixo de zero.
  - Nenhum ML cumpriu a regra. A solução final é **SARIMA na Rede e em Tongxiang, ETS em Nanhu e SARIMAX com calendário em Xiuzhou**.
  - A seleção é congelada em `frozen_selection.json` antes de ler o teste.

## 2. Teste final (2021-Q4, avaliado uma única vez)

| Nível | Solução final | MédiaHora-7d | Melhoria |
|---|---:|---:|---:|
| Rede | 0,843 | 0,926 | 9% |
| Nanhu | 0,835 | 0,887 | 6% |
| Tongxiang | 0,803 | 0,851 | 6% |
| Xiuzhou | 0,949 | 1,012 | 6% |

*(MASE; menor é melhor.)* A solução final também é melhor do que o boosting e a MLP otimizados em todos os níveis.

## 3. Diagnóstico de erros

- **Horizonte:** o erro é maior nas horas de mais procura (h13–h18) do que de madrugada.
- **Picos:** são sistematicamente subestimados, e fora de pico a previsão fica ligeiramente acima do real.
- **Feriados vs dias normais** (protocolo da Task 1): a semana do Dia Nacional é a mais difícil (MASE 0,95–1,22). O sábado de compensação é bem previsto pela solução final, mas não pelas médias simples.
- **Sensibilidade às quebras de Nanhu** (protocolo da Task 1): a conclusão mantém-se. O ETS adapta-se à queda de procura com viés ≈ 0.
- **Coerência entre níveis:** a previsão da Rede fica, em média, 1,4 sessões/h acima da soma dos distritos. É preciso reconciliar as previsões antes de usar os totais.
- **Impacto operacional:**
  - O volume diário da Rede é bem previsto (−1,4%).
  - O pico diário fica abaixo do real em mais de 10% em 61% dos dias. Para cobrir o pico em 90% dos dias, é preciso uma margem de cerca de +30% na Rede.

## 4. Síntese do projeto

A secção 6 do caderno responde à pergunta geral do projeto. Também inclui:
- uma tabela com o contributo de cada fonte de informação: o histórico e o perfil diário dominam, o calendário ajuda pontualmente e a meteorologia não ajuda nada;
- os resultados de cada Task, as limitações e as recomendações: modelos de quantis para os picos, reconciliação entre níveis e informação sobre os postos ativos.

## Saídas em `task5_outputs/`

- `frozen_selection.json`: seleção congelada antes do teste.
- `optimization_summary_task5.csv`, `tuning_task5.csv`, `validation_*_task5.csv`: otimização em desenvolvimento.
- `test_predictions_task5.csv`, `test_summary_task5.csv`, `test_times_task5.csv`: teste final.
- `test_diagnostics_task5.csv`, `test_by_day_type_task5.csv`, `test_sensitivity_capacity_task5.csv`: diagnóstico de erros.
- `test_coherence_task5.csv`, `test_daily_network_task5.csv`, `test_operational_impact_task5.csv`: coerência e impacto operacional.

**Declaração de IA:** o enunciado exige declarar no relatório final o uso de ferramentas de IA.
