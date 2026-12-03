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
- Explicações: [Explicacao_Task2.md](./Explicacao_Task2.md) (Task 2) e [Divisao_Task3.md](./Divisao_Task3.md) (divisão da Task 3).

## Task 3 — Machine Learning

Depois de gerar os artefactos da Task 1 e os resultados da Task 2, executar o caderno `task3.ipynb` (na pasta `Parte2`, com `jupyter nbconvert --to notebook --execute task3.ipynb --inplace`, ou célula a célula). O caderno avalia Ridge, HistGradientBoosting e MLP nos quatro folds de validação, compara com a MédiaHora-7d e com os selecionados da Task 2, testa estratégias de treino (modelo global vs 24 modelos, perda L1 vs L2), mede a importância dos atributos e deixa o teste 2021-Q4 intocado. Demora cerca de 10 minutos. Ver [Explicacao_Task3.md](./Explicacao_Task3.md) para o desenho dos atributos, modelos e saídas.
