# Task 3 — Machine Learning: divisão por 3 pessoas

O enunciado pede, na Task 3: (1) escolher, configurar e justificar os algoritmos; (2) desenhar o espaço de atributos (histórico, dependências temporais, padrões recorrentes, contexto) alinhado com os horizontes e o protocolo da Task 1; (3) treinar e avaliar com validação temporal estrita; (4) comparar diretamente com a Task 2 e as baselines; (5) discutir pontos fortes, limitações e adequação operacional.

A divisão abaixo parte esses pontos em três blocos com ficheiros e responsabilidades separados, para evitar conflitos no Git. **Pessoa A, B e C** são papéis: troquem os nomes como quiserem.

## 0. Combinar antes de começar (todos, ~1 h)

Estas decisões têm de ser iguais para as três pessoas, senão os resultados não são comparáveis.

| Decisão | Proposta |
|---|---|
| Protocolo | O da Task 1 (`protocol_task1.json`): emissão às 00:00, h = 1…24, 4 folds, teste 2021-Q4 **intocado** |
| Estratégia | **Direta**: um único modelo por nível com h como atributo, ou um modelo por horizonte (B testa as duas) |
| Interface do modelo | Igual à da Task 2 (`fit` / `predict(y_hist)`, devolve 24 valores), mas o `predict` também recebe as séries dos outros níveis até T0 (para atributos agregados) |
| Alvo | `log1p` como na Task 2 (comparar também sem transformação) e previsões cortadas a 0 |
| Regra dos *lags* | um *lag* L só é usado no horizonte h se L ≥ h (com emissão às 00:00, 24/48/168/336 h servem em todos os horizontes) |
| Meteorologia | só D−1 (e D−2 como sensibilidade); o dia D só como oráculo diagnóstico |
| Fasquia a bater | tabela de selecionados da Task 2 (`task2_final_selection.json`) e a MédiaHora-7d |
| Ficheiros | `task3_a.ipynb`, `task3_b.ipynb`, `task3_c.ipynb`, cada um na sua branch; junta-se tudo no `task3.ipynb` no fim |

## 1. Pessoa A — Atributos e modelos lineares

**Objetivo:** construir o espaço de atributos (a parte que o enunciado mais enfatiza) e o modelo linear regularizado como ML de referência.

- **Construção dos atributos** (função única `build_features(...)`, usada por B e C):
  - histórico do próprio nível: *lags* (24, 48, 72, 168, 336 h), médias da mesma hora nos últimos 7 dias e da mesma hora da semana nas últimas 4 semanas, médias móveis (24 h, 7 d), razão 7 d recentes / 7 d anteriores;
  - agregados: procura dos outros distritos e da rede com as mesmas regras, nº de postos ativos nos últimos 7 dias;
  - calendário: hora, dia da semana, fim de semana, feriado, dia útil de compensação, véspera e dia seguinte a feriado (codificação cíclica seno/cosseno da hora);
  - meteorologia desfasada D−1 e D−2;
  - horizonte h (para o modelo único).
- **Verificações de fuga de informação:** teste automático de que nenhum atributo usa dados após T0 (por exemplo, truncar o histórico em T0 e confirmar que o vetor de atributos não muda), e a regra L ≥ h. Documentar a tabela atributo → disponibilidade em T0.
- **Modelos:** Ridge, Lasso/ElasticNet (e, se houver tempo, regressão linear com interações hora × dia da semana). Padronização feita só com o treino de cada fold.
- **Entrega:** `build_features`, tabela de atributos com justificação, resultados dos lineares nos 4 folds e 4 níveis, ablação por grupos de atributos (sem agregados, sem calendário, sem meteorologia).

## 2. Pessoa B — Modelos não lineares (árvores e boosting)

**Objetivo:** os modelos com maior potencial de ganho, incluindo nos picos e feriados.

- **Algoritmos:** Random Forest e *gradient boosting* (`HistGradientBoostingRegressor` do scikit-learn, sem dependências extra; LightGBM/XGBoost opcionais).
- **Estratégia multi-passo:** comparar (i) um modelo único com h como atributo e (ii) um modelo por horizonte (24 modelos), quanto a erro e custo.
- **Treino:** janela expansiva por fold; **otimização de hiperparâmetros só dentro da validação** (por exemplo, a profundidade, a taxa de aprendizagem e o número de árvores, pesquisa pequena, igual para todos os níveis ou por nível, justificar). O teste nunca entra.
- **Funções de perda:** erro quadrático vs absoluto (MAE alinha com a métrica principal) e `log1p` vs escala original.
- **Interpretação:** importância dos atributos (permutação, em validação) e perfil de erro por hora do dia (picos).
- **Entrega:** resultados nos 4 folds e níveis, tabela de configurações, importância dos atributos, discussão sobre se os picos melhoram face à Task 2 (que os achatava).

## 3. Pessoa C — Avaliação, comparação e síntese

**Objetivo:** o motor de comparação, o terceiro algoritmo e o texto final.

- **Integração no motor da Task 2:** adaptar a interface para modelos ML (acesso às séries de todos os níveis), garantindo que reproduz as baselines e a Task 2 exatamente (as mesmas asserções).
- **Modelo adicional:** rede neuronal simples (`MLPRegressor`, ou um modelo recorrente se houver tempo) com os mesmos atributos, como contraponto a B.
- **Comparação direta** com Task 2 e baselines: MASE, MAE, RMSE por nível, por horizonte, por fold e por mês; IC 95% da diferença pareada (bootstrap de blocos de 7 dias, como na Task 2); aplicação da regra de seleção e do critério de parcimónia; picos (acerto da hora e erro do valor); custo (tempo de treino e de previsão); coerência rede vs soma dos distritos.
- **Resíduos e estabilidade:** erro por hora, por tipo de dia (feriado, fim de semana) e o salto de nível de Nanhu em 2021-09.
- **Teste final (uma única vez):** quando A e B congelarem as configurações, corre o modelo ML selecionado por nível, a referência e o melhor estatístico no teste 2021-Q4, com e sem os 14 dias após as quebras de capacidade de Nanhu (sensibilidade da Task 1).
- **Síntese:** forças, limitações e adequação operacional; resposta à pergunta geral do projeto (estatístico vs ML).

## 4. Ordem de trabalho

| Fase | Quem | O quê |
|---|---|---|
| 0 | todos | decisões da secção 0; A publica a primeira versão de `build_features` (só com *lags* e calendário, para B e C começarem) |
| 1 | A, B, C em paralelo | A completa atributos e lineares; B treina e afina árvores/boosting; C adapta o motor e faz o MLP |
| 2 | todos | congelar configurações por nível (decididas só com validação) |
| 3 | C (com A e B a rever) | teste final único, comparação global e síntese |
| 4 | todos | juntar em `task3.ipynb`, revisão cruzada, `Explicacao_Task3.md` |

## 5. Dependências e riscos

- **B e C dependem de A** para os atributos: por isso a fase 0 entrega cedo uma versão simples e A só acrescenta grupos depois. Qualquer mudança a `build_features` avisa-se no grupo, porque altera os resultados de todos.
- **Fuga de informação** é o risco principal (agregados dos outros níveis e meteorologia): rever os atributos entre pessoas.
- **Tempo de treino:** limitar a pesquisa de hiperparâmetros (o SARIMAX da Task 2 já leva ~30 min a correr tudo).
- **Teste:** não ver os resultados do teste antes de congelar. Se algo for mudado depois, o teste deixa de ser independente.

## 6. Mapeamento com o enunciado

| Exigência da Task 3 | Responsável |
|---|---|
| Selecionar, configurar e justificar algoritmos | A (lineares), B (árvores/boosting), C (MLP) |
| Representação de histórico, dependências temporais, padrões recorrentes e contexto | A |
| Alinhamento com os horizontes e o protocolo da Task 1 | A (regra dos *lags*), B (estratégia multi-passo), C (motor) |
| Validação temporal estrita | C (motor), B (afinação só em validação) |
| Comparação com Task 2 e baselines | C |
| Pontos fortes, limitações e adequação operacional | C, com contributos de A e B |
