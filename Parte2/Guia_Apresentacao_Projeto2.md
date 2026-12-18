# Projeto 2 — revisão e guia de apresentação

## 1. Mensagem central

> Prever, todos os dias à meia-noite, o número de sessões de carregamento em cada uma das 24 horas seguintes, tanto para a rede como para três distritos. Comparámos métodos simples, estatísticos, de aprendizagem automática e redes recorrentes. Neste conjunto de dados, os modelos estatísticos foram a opção mais robusta em validação e, na avaliação final, ficaram abaixo da baseline MédiaHora-7d em erro nos quatro níveis. Persistem riscos na previsão de picos, na coerência geográfica e na generalização.

O objetivo é prever **sessões iniciadas por hora**, não energia consumida, número de veículos em carregamento simultâneo ou custo operacional.

## 2. Revisão: pontos fortes

- **Problema operacional claro:** uma emissão diária às 00h, com previsões de h1 a h24, e avaliação na rede e nos distritos Nanhu, Tongxiang e Xiuzhou.
- **Comparação abrangente e com baseline forte:** MédiaHora-7d, métodos estatísticos, aprendizagem automática e LSTM/GRU são avaliados no mesmo enquadramento temporal.
- **Validação temporal:** quatro folds trimestrais expansivos, com treino anterior à validação; a afinação da Task 5 usa os últimos 28 dias do treino de cada fold.
- **Cuidado com informação futura:** regras de lags, separação temporal e exclusão das variáveis de transação que só são conhecidas mais tarde. A Task 5 guarda a seleção antes de carregar os alvos do teste nessa execução.
- **Seleção prudente:** a substituição do estatístico pelo ML otimizado exigia melhoria média, vitórias em pelo menos três folds e intervalo bootstrap pareado favorável, tanto contra o estatístico como contra a baseline. Nenhum candidato cumpriu a regra.
- **Análise para além da média:** erros por hora e regime, viés de pico, custo indicativo e incoerência entre rede e distritos.
- **Resultados negativos assumidos:** uma arquitetura mais complexa não é apresentada como melhor apenas por ser mais moderna.

## 3. Pontos fracos e prioridades antes da entrega

### Prioridade 1 — alinhar relatório, notebooks e resultados

1. **O relatório PDF não corresponde à versão atual da Task 4.** O [relatório existente](./Relatorio_Task1_Task2_Task3_Task4.pdf), páginas 12–16, descreve um decoder recorrente, MSE/Adam, até 100 épocas e apresenta, por exemplo, MASE GRU de 1,274 na rede. O [notebook combinado](./MINDD-GPA-1260527-1211883-1231261-Tasks1a4.ipynb) descreve uma cabeça densa, Huber/AdamW, até 25 épocas e apresenta GRU de 0,931 na rede. Podem ser versões de experiências diferentes, mas **não devem ser apresentadas como se fossem a mesma execução**. Atualizar texto, tabelas, gráficos e conclusões do relatório com os resultados da versão efetivamente entregue.
2. **O relatório não contém a Task 5.** Acrescentar otimização, escolha congelada, resultados de teste, diagnósticos e limitações. O PDF ainda diz que o teste não foi avaliado; essa afirmação já não é válida para o projeto completo.
3. **O [notebook separado da Task 4](./task4.ipynb) tem texto inconsistente com o código:** refere dimensões `{32, 64}`, 40 épocas e paciência 6; o código usa `{16, 32}`, 25 e paciência 4. O texto do notebook combinado já reflete o código. Corrigir se o notebook separado também for entregue.
4. **Declarar o uso de IA no relatório final**, com as ferramentas e contributos efetivos do grupo. O PDF atual não contém uma declaração identificável de IA. Rever, compreender e validar independentemente todo o conteúdo; não inventar o grau de utilização.

### Prioridade 2 — ser transparente sobre o teste

O código da Task 5 congela as escolhas antes de carregar os alvos de teste nessa execução. Contudo, a exploração da Task 1 mostra a série completa e identifica a interrupção de registos de postos em **13 de dezembro de 2021**, já dentro do teste. Por isso, não é rigoroso afirmar que o período de teste esteve totalmente oculto durante todo o projeto ou que o protocolo foi definido sem qualquer conhecimento desse período. A inspeção, por si só, não prova que os modelos tenham sido escolhidos com base no desempenho no teste, mas limita a força da afirmação de independência.

Explicar este facto e distinguir o bloqueio de dados na execução da Task 5 da exposição exploratória anterior. Para uma avaliação verdadeiramente nova, reservar dados posteriores, que não tenham orientado decisões. **Não voltar a escolher modelos com os resultados de 2021-Q4.**

### Prioridade 3 — completar o que o protocolo prometeu

- O [protocolo](./protocol_task1.json) prevê resultados sem os 14 dias após cada quebra de Nanhu, por nível. A [Task 5](./task5.ipynb) apresenta o teste completo, mas não encontrei essa análise no notebook. A secção 5 deste guia apresenta um cálculo descritivo adicional sobre as previsões já guardadas; integrá-lo no relatório identificando claramente as exclusões e a exposição anterior do teste.
- O protocolo também prevê resultados de teste separados por feriados e dias normais, MAE/RMSE/MASE por horizonte, acerto da hora de pico e erro do pico diário. O notebook mostra uma parte dos diagnósticos, mas não todas estas tabelas. A secção 5 apresenta alguns cálculos complementares, sem nova seleção.
- **Reprodutibilidade da entrega:** o notebook combinado contém apenas as Tasks 1–4; a Task 5 está separada. A execução depende de dados e artefactos externos, incluindo `Charging_Data.csv`, o protocolo e saídas anteriores. [requirements.txt](./requirements.txt) indica limites mínimos de versões, não um ambiente totalmente fixado. Preparar o conjunto de ficheiros exigido, instruções e versões efetivas; verificar numa pasta limpa. Não presumir que o notebook isolado seja autocontido.

### Melhorias futuras, em novos dados

- Estudar previsão probabilística e intervalos, e avaliar cobertura e amplitude.
- Testar reconciliação hierárquica e formas de melhorar picos, sem usar o teste já observado para selecionar.
- Confirmar quando os dados meteorológicos ficam disponíveis: o D−1 é uma **hipótese**, não uma garantia do ficheiro. A solução estatística final usa calendário quando indicado, não meteorologia observada futura.
- Investigar falhas de recolha: horas sem sessões são tratadas como zero, mas podem não ser todas procura realmente nula.
- Investigar eventos de capacidade: postos deixarem de registar não prova, por si só, desativação física nem a causa da alteração.
- Mais dados, períodos de avaliação e testes de deriva; quantificar também impacto económico e custos de infraestrutura antes de recomendar produção.

## 4. Resultados principais

### 4.1 Validação — média de MASE nos quatro folds

| Nível | MédiaHora-7d | Estatístico selecionado | Melhor ML da Task 3 | LSTM | GRU |
|---|---:|---:|---:|---:|---:|
| Rede | 0,825 | **0,774** | 0,793 | 1,109 | 0,931 |
| Nanhu | 0,639 | **0,616** | 0,618 | 0,755 | 0,750 |
| Tongxiang | 0,834 | **0,779** | 0,804 | 0,931 | 0,890 |
| Xiuzhou | 0,890 | **0,835** | 0,847 | 1,113 | 1,099 |

Menor é melhor. Nesta versão da Task 4, GRU tem menor MASE agregado do que LSTM nos quatro níveis, mas nenhuma das RNN supera o estatístico selecionado nem a MédiaHora-7d. As tabelas usam os resultados das Tasks 1–4; o ML otimizado da Task 5 é uma experiência adicional.

Na Task 5, por exemplo, o boosting de Tongxiang passou de 0,804 para 0,801, mas ficou acima do estatístico em 0,779 e não cumpriu os critérios para substituição. A afinação é limitada e reutiliza folds já explorados: não prova que nenhum modelo de ML possa vir a ser melhor.

### 4.2 Teste final — outubro a dezembro de 2021

| Nível | Solução congelada | MAE | RMSE | MASE | MASE MédiaHora-7d |
|---|---|---:|---:|---:|---:|
| Rede | SARIMA | 6,003 | 7,917 | 0,843 | 0,926 |
| Nanhu | ETS | 2,112 | 2,984 | 0,835 | 0,887 |
| Tongxiang | SARIMA | 3,597 | 4,708 | 0,803 | 0,851 |
| Xiuzhou | SARIMAX com calendário | 3,975 | 5,427 | 0,949 | 1,012 |

MAE e RMSE estão em sessões/hora. São 92 dias × 24 horas por nível. A solução teve menor MASE do que a MédiaHora-7d nos quatro níveis **neste teste**; as diferenças são descritivas, sem teste de significância reportado para este trimestre. A exposição exploratória referida na secção 3 deve acompanhar qualquer descrição do teste.

**Leitura correta do MASE:** divide o MAE do modelo pelo erro médio do seasonal naïve de 24 horas calculado no treino, a partir de abril de 2020. MASE inferior a 1 não demonstra, por si só, vitória sobre o seasonal naïve executado no próprio teste. Essa comparação exige calcular o erro real da baseline no mesmo período. As médias de validação e o valor de teste também usam escalas de treino diferentes.

Fontes: [resultados da Task 4](./task4_outputs/summary_task4_cv.csv), [otimização](./task5_outputs/optimization_summary_task5.csv), [seleção congelada](./task5_outputs/frozen_selection.json) e [resultados de teste](./task5_outputs/test_summary_task5.csv).

## 5. Diagnósticos adicionais para a defesa

Os seguintes cálculos foram feitos a partir das [previsões de teste guardadas](./task5_outputs/test_predictions_task5.csv), sem voltar a ajustar ou escolher modelos. São análises descritivas do teste já observado.

### Sensibilidade às interrupções de registo

O protocolo exclui os 14 dias seguintes a cada data de interrupção em Nanhu. Dentro do teste, isto remove **26 dias**: 1–12 de outubro e 14–27 de dezembro. Restam 66 dias, ou 1 584 previsões horárias por nível. A escala MASE continua a ser a do treino completo, tal como no resultado principal.

| Nível | MASE: teste completo | MASE: sem os 26 dias | MAE: sem os 26 dias |
|---|---:|---:|---:|
| Rede | 0,843 | 0,839 | 5,979 |
| Nanhu | 0,835 | 0,892 | 2,255 |
| Tongxiang | 0,803 | 0,800 | 3,585 |
| Xiuzhou | 0,949 | 0,916 | 3,836 |

**Interpretação:** não se verifica uma melhoria em todos os níveis: em Nanhu o MASE aumenta nesta amostra reduzida. A exclusão altera também a composição temporal dos dias; não permite atribuir causalmente a diferença às interrupções. A data de dezembro foi identificada através da exploração do próprio período de teste.

### Feriados e dias normais

Na rede, o MAE foi **7,125** em feriados e **5,910** em dias não feriados. O teste contém apenas sete dias rotulados como feriado, ou 168 horas, contra 2 040 horas nos restantes dias. A diferença é descritiva e não prova um efeito causal dos feriados. O calendário rotulado vem de [hourly_series_task1.csv](./hourly_series_task1.csv).

### Pico diário

Na rede, o pico diário médio observado foi **72,88** sessões/hora e o pico diário médio previsto **63,52**; são médias de máximos diários, não necessariamente à mesma hora. Calculando o acerto quando as horas dos máximos diferem no máximo uma hora, obtém-se **60,9% dos 92 dias**; o erro absoluto médio entre os valores máximos diários é **10,012 sessões/hora**. No cálculo, quando há empate, usa-se a primeira hora do máximo. Estas medidas não determinam, por si só, o custo ou o impacto em capacidade.

As horas efetivamente observadas acima do P90 do treino foram subestimadas em todos os níveis e meses do teste. Trata-se de um agrupamento **retrospetivo pelo valor observado**: é útil para diagnosticar picos, mas não identifica previamente, em operação, as horas que serão de pico.

A diferença média entre previsão da rede e soma das previsões dos distritos foi **+1,36 sessões/hora**; a diferença absoluta média, **1,61**. É uma medida de incoerência entre previsões, não um erro face à procura real.

## 6. Roteiro de apresentação

Sugestão de oito slides; adaptar a profundidade e o tempo às regras da disciplina. Distribuir a fala entre os elementos do grupo.

### Slide 1 — Problema e objetivo

- Mostrar: rede, três distritos e linha temporal de uma emissão.
- Dizer: «Às 00h queremos prever quantas sessões se iniciam em cada hora do dia. Isto pode apoiar planeamento, mas não mede diretamente energia ou ocupação.»

### Slide 2 — Dados e desafios

- Mostrar: evolução horária/diária e padrões de procura.
- Dizer: «Temos 17 544 horas em 2020–2021. Há sazonalidade diária, períodos anómalos e interrupções de registo em Nanhu. Uma hora sem transações é tratada como zero, com ressalva de possíveis falhas de recolha.»

### Slide 3 — Protocolo temporal

- Mostrar: esquema dos quatro folds expansivos e do teste 2021-Q4.
- Dizer: «Treinamos sempre no passado e avaliamos depois. Os modelos recebem apenas informação considerada disponível à emissão. A seleção na Task 5 foi congelada antes de ler os alvos do teste nessa execução; contudo, a exploração anterior já tinha mostrado informação do período de teste.»

### Slide 4 — Referências e modelos

- Mostrar: baseline → ETS/SARIMA/SARIMAX → ML → LSTM/GRU.
- Dizer: «A MédiaHora-7d é uma comparação forte. Avaliámos modelos mais sofisticados para verificar se justificavam a complexidade adicional.»

### Slide 5 — Validação e otimização

- Mostrar: tabela resumida da secção 4.1 e exemplo do boosting em Tongxiang.
- Dizer: «Os estatísticos tiveram menor MASE nos quatro níveis. A GRU superou a LSTM nesta execução, mas ficou atrás dos estatísticos e da baseline. A otimização de ML não cumpriu as condições de substituição.»

### Slide 6 — Teste final

- Mostrar: tabela da secção 4.2, identificando modelos e baseline.
- Dizer: «As soluções congeladas tiveram menor erro do que a MédiaHora-7d neste trimestre. A comparação é descritiva e devemos reconhecer a exposição exploratória prévia ao período.»

### Slide 7 — Erros e limitações

- Mostrar: gráfico de picos, diferença rede versus distritos e, se houver tempo, sensibilidade.
- Dizer: «O erro é maior em horas mais movimentadas, os picos tendem a ser subestimados e as previsões não são automaticamente coerentes entre níveis. O teste sem os dias selecionados não melhora necessariamente todos os resultados.»

### Slide 8 — Conclusão e próximos passos

- Mostrar: três mensagens: baseline forte, modelos estatísticos preferidos, limitações operacionais.
- Dizer: «Para estes dados, a complexidade adicional não trouxe uma melhoria robusta face aos estatísticos. Os próximos passos são obter dados verdadeiramente novos, melhorar a análise de picos e testar intervalos e reconciliação.»

## 7. Perguntas prováveis e respostas curtas

**1. O que estão a prever?**  
O número de sessões iniciadas em cada intervalo de uma hora, para as 24 horas do dia, na rede e em cada distrito.

**2. O que significa T0?**  
É o instante da emissão, às 00h locais. O último histórico observado vai até à hora que começa em T0−1h; h1 corresponde a 00h–01h e h24 a 23h–24h.

**3. Porque não usar MAPE?**  
Porque há horas com zero sessões: a divisão pelo valor real torna a métrica indefinida ou instável.

**4. O que é MAE? E RMSE?**  
O MAE é a média do erro absoluto em sessões/hora. O RMSE dá maior peso aos erros grandes e usa a mesma unidade.

**5. O que é MASE?**  
É o MAE dividido pelo erro médio de uma previsão sazonal naïve de 24 horas calculado no treino. É adimensional e permite contextualizar o erro pela escala histórica de cada série.

**6. MASE menor que 1 prova que vencemos o naïve no teste?**  
Não. O denominador é calculado no treino; para comparar no teste é preciso avaliar diretamente o naïve nas mesmas horas.

**7. Porque há quatro folds temporais?**  
Para testar em diferentes trimestres mantendo a ordem cronológica e usando janelas de treino expansivas. Quatro períodos ajudam a estudar estabilidade, mas continuam a ser uma amostra limitada.

**8. Porque não usar divisão aleatória?**  
Porque poderia colocar observações futuras no treino de previsões do passado e dar uma estimativa otimista.

**9. Houve fuga de informação?**  
As entradas dos modelos seguem regras temporais e a Task 5 congela a escolha antes de ler os alvos do teste nessa execução. Porém, a exploração inicial visualizou o período completo e identificou um evento em dezembro. Não devemos afirmar que o teste foi completamente invisível ao longo do projeto.

**10. Como funciona a meteorologia?**  
O resumo de D−1 é admitido apenas sob a hipótese de estar disponível às 00h de D; isso não é garantido pelo ficheiro. A meteorologia observada de D é um oráculo diagnóstico e não deve entrar numa previsão operacional. Os modelos estatísticos finais selecionados não necessitam de meteorologia futura.

**11. Porque escolher MédiaHora-7d como baseline?**  
Porque apresentou desempenho forte na validação entre as referências testadas. Um método mais complexo deve demonstrar valor acrescentado face a uma referência simples relevante.

**12. O que fazem ETS, SARIMA e SARIMAX?**  
ETS modela nível e sazonalidade com suavização exponencial; SARIMA modela dependências temporais e sazonais; SARIMAX acrescenta variáveis externas, aqui calendário para o modelo selecionado de Xiuzhou.

**13. Qual é a diferença entre validação e teste?**  
A validação apoia comparação e seleção no desenvolvimento. O teste avalia descritivamente a solução já congelada num período posterior; neste projeto a sua independência é limitada pela exposição exploratória prévia.

**14. O estado do modelo estatístico pode ser atualizado durante o teste?**  
Sim. Na simulação walk-forward, as observações de dias anteriores já são conhecidas na emissão seguinte e atualizam o estado. Isso não equivale a usar observações futuras do dia previsto nem a voltar a escolher o modelo.

**15. Porque não escolher a RNN?**  
Na versão atual, LSTM e GRU tiveram maior MASE agregado do que os estatísticos e a MédiaHora-7d nos quatro níveis. Isso não significa que redes recorrentes sejam sempre piores noutros dados ou configurações.

**16. A GRU é melhor do que a LSTM?**  
Teve menor MASE agregado nos quatro níveis nesta execução. A conclusão está limitada ao desenho e aos dados usados; o relatório PDF antigo mostra outra experiência e deve ser atualizado.

**17. O que foi otimizado na Task 5?**  
Uma grelha limitada de MLP e boosting, afinada temporalmente dentro de cada fold. Os modelos estatísticos mantiveram as configurações selecionadas na Task 2; não foi feita uma pesquisa exaustiva de todos os modelos.

**18. Porque é que o melhor valor médio não chega para selecionar?**  
Porque um ganho pequeno pode depender de um único período ou de flutuações. A regra inclui consistência em folds e um intervalo bootstrap pareado; ainda assim, muitos candidatos nos mesmos folds podem induzir otimismo de seleção.

**19. Os ganhos no teste são estatisticamente significativos?**  
O notebook não apresenta um teste de significância para essas diferenças. Podemos dizer que o erro observado foi menor, não que ficou demonstrada significância.

**20. O que aconteceu nos picos?**  
As horas observadas acima do P90 do treino tiveram viés negativo em todos os níveis e meses. É uma análise retrospetiva; não significa que o modelo saiba previamente quais serão essas horas.

**21. Erro maior em h13–h18 prova que a distância do horizonte é a causa?**  
Não. Com emissão fixa às 00h, horizonte e hora do dia coincidem; maior procura nessas horas também pode explicar parte da diferença.

**22. Porque é que a previsão da rede não é igual à soma dos distritos?**  
Os modelos são ajustados e preveem separadamente. A reconciliação hierárquica pode impor coerência, mas ainda não foi aplicada nem avaliada em novos dados.

**23. As quebras de Nanhu foram comprovadamente desativações?**  
Não. Os registos de determinados postos terminaram; os dados não distinguem desativação, avaria ou perda de recolha.

**24. Porque se excluem alguns dias na sensibilidade?**  
Para descrever como as métricas mudam sem os 14 dias seguintes às interrupções identificadas, mantendo o teste completo como resultado principal. A exclusão não identifica um efeito causal e a data de dezembro era informação do próprio teste.

**25. O modelo está pronto para produção?**  
Não apenas com esta avaliação. Faltam, entre outros aspetos, confirmação da disponibilidade dos dados, monitorização, previsão probabilística, coerência, análise de falhas e validação em novos períodos.

**26. Como foram medidos os custos?**  
Como tempos de ajuste e previsão nesta máquina; não incluem toda a geração de atributos nem cenários de produção. Os tempos das RNN em MPS são indicativos e devem ser comparados com prudência devido à sincronização do dispositivo.

**27. Foi usada inteligência artificial?**  
Descrever com transparência as ferramentas e os usos reais, incluindo apoio na elaboração e revisão de código ou texto, se aplicável. O grupo continua responsável por compreender, executar e validar o trabalho.

## 8. Lista final de verificação

- [ ] Escolher e identificar claramente a versão final dos notebooks e dos resultados.
- [ ] Atualizar o relatório: Task 4 coerente com a execução entregue e inclusão integral da Task 5.
- [ ] Corrigir o texto do notebook separado da Task 4, caso seja entregue.
- [ ] Acrescentar os diagnósticos em falta do protocolo e identificar a exposição prévia do teste.
- [ ] Declarar a utilização efetiva de IA.
- [ ] Confirmar os ficheiros, dados, dependências, versões e instruções para execução numa pasta limpa.
- [ ] Treinar a apresentação e verificar que todos conseguem explicar objetivo, métricas, validação, teste e limitações.

Este guia não altera os notebooks, os modelos ou a seleção congelada.
