# Parte 2 — Previsão day-ahead da procura de carregamento (EV)

## Como reproduzir

1. Instalar as dependências: `pip install -r requirements.txt` (testado com Python 3.12, statsmodels 0.15, pandas 3.1, numpy 2.5).
2. **Task 1 e Task 2** (um só caderno, `task1.ipynb`: Parte I = Task 1, Parte II = Task 2). A Parte I precisa do ficheiro bruto `Charging_Data.csv` (não está no repositório, tem ~85 MB). O caderno procura-o por esta ordem: variável de ambiente `MINDD_DATA`, pasta do caderno, pasta acima e `~/Downloads`. Gera `hourly_series_task1.csv`, `daily_weather_task1.csv` e `protocol_task1.json` na pasta onde é executado.
3. A Parte II (Task 2) lê esses três ficheiros (as duas séries em CSV e o protocolo estão versionados, por isso, sem o ficheiro bruto, pode executar-se só a Parte II, a partir do título «Task 2») e escreve em `task2_outputs/`. Demora algumas dezenas de minutos em 12 núcleos (o SARIMAX é a parte lenta).

```bash
cd Parte2
MINDD_DATA=/caminho/para/Charging_Data.csv jupyter nbconvert --to notebook --execute task1.ipynb --inplace --ExecutePreprocessor.timeout=10800
```

## Notas

- Os ficheiros `preds_task2_*.csv` e outros CSV de `task2_outputs/` não são versionados (`.gitignore`); são regenerados pela Task 2.
- No `statsmodels` 0.15 em macOS, o suavizador do filtro de Kalman provocou falhas esporádicas (*segfault*) dentro de processos paralelos. A Task 2 usa por isso só o filtro (`fit_filter` e `extend_filter`), que dá os mesmos resultados.
- Resumo de todas as Tasks num só documento: [Explicacao_Parte2.md](./Explicacao_Parte2.md).
- Explicações: [Explicacao_Task2.md](./Explicacao_Task2.md) (Task 2) e [Divisao_Task3.md](./Divisao_Task3.md) (divisão da Task 3).

## Task 3 — Machine Learning

Depois de gerar os artefactos da Task 1 e os resultados da Task 2, executar o caderno `task3.ipynb` (na pasta `Parte2`, com `jupyter nbconvert --to notebook --execute task3.ipynb --inplace`, ou célula a célula). O caderno avalia Ridge e HistGradientBoosting nos quatro folds de validação, compara com a MédiaHora-7d e com os selecionados da Task 2 e deixa o teste 2021-Q4 intocado. Ver [Explicacao_Task3.md](./Explicacao_Task3.md) para o desenho dos atributos, modelos e saídas.

## Task 4 — RNN e comparação entre paradigmas

Depois das Tasks 1–3, selecionar no VS Code o kernel **Python (mindd, PyTorch)** e executar todas as células de `task4.ipynb` por ordem (Run All), com o diretório de trabalho na pasta `Parte2` ou na raiz do projeto. Se o kernel não aparecer, atualizar a lista de kernels; alternativamente, instalar `requirements.txt` no ambiente Python selecionado e reiniciar o kernel.

O caderno usa uma janela de entrada de 168 horas com as séries dos quatro níveis, calendário futuro conhecido e previsão direta das próximas 24 horas. Treina LSTM e GRU nos quatro folds expansivos; escolhe a dimensão oculta e as épocas numa validação interna dos últimos 28 dias de treino. Usa MPS em Macs compatíveis e, caso contrário, CPU. O período de teste 2021-Q4 é excluído do desenvolvimento e da avaliação.

Previsões, métricas por fold/horizonte/nível, curvas de treino, tempos e figuras ficam em `task4_outputs/`. Ver [Explicacao_Task4.md](./Explicacao_Task4.md) para o desenho experimental e as saídas. O relatório consolidado das quatro tarefas é `Relatorio_Task1_Task2_Task3_Task4.pdf`.

## Task 5 — Otimização, seleção e teste final

Executar `task5.ipynb` na pasta `Parte2`, depois das Tasks 1–3 (precisa de `hourly_series_task1.csv`, `daily_weather_task1.csv`, `protocol_task1.json`, `task2_outputs/task2_final_selection.json` e `task3_outputs/predictions_task3_comparison.csv`), por exemplo com `jupyter nbconvert --to notebook --execute task5.ipynb --inplace`. Demora cerca de 25 minutos (medido num portátil macOS), sobretudo pelos ajustes estatísticos repetidos no reajuste mensal da secção 4.5d. O caderno só lê o teste depois de gravar `task5_outputs/frozen_selection.json`; se a seleção recalculada diferir da gravada, pára de propósito. A secção 4.5 (com as funções auxiliares definidas no próprio caderno) traz as melhorias pós-teste (reconciliação, combinação, quantis para picos, reajuste mensal e intervalos no teste), todas escolhidas na validação e descritivas. Ver [Explicacao_Task5.md](./Explicacao_Task5.md).

Os resultados ficam em `task5_outputs/`. Os CSV desta pasta estão versionados à força (`git add -f`), apesar do `*.csv` do `.gitignore`: ao criar ficheiros novos é preciso repetir o `-f`.

## Declaração de utilização de IA

O enunciado exige declarar o uso de ferramentas de IA. A revisão crítica da Parte 2 e as extensões da secção 4.5 da Task 5 (células novas de `task5.ipynb`), bem como as correções de documentação associadas, foram feitas com apoio de um assistente de IA (GitHub Copilot, no VS Code) e verificadas por execução do caderno. O grupo deve completar esta declaração com o restante uso de IA no projeto.
