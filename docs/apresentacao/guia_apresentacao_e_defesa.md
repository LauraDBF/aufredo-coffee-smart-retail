# Guia de apresentação e defesa do case

## Roteiro de fala: 30 minutos

Use os primeiros 28 minutos para apresentar e demonstrar o produto. Reserve os 2 minutos finais para perguntas. O tempo da demonstração pode ser ajustado ao ritmo da conversa.

| Tempo | Slides | Bloco | Foco da fala |
|---|---:|---|---|
| 00:00–02:00 | 1 | Abertura | Apresente o problema como uma investigação de dados com fontes limitadas. Antecipe os três eixos: comportamento de compra, previsão diária e produto analítico local. |
| 02:00–05:00 | 2–3 | Contexto e qualidade dos dados | Mostre as perguntas que orientaram o trabalho. Explique por que os CSVs ficaram separados, o que cada fonte contém e o que não pode ser inferido. Destaque datas ausentes como desconhecidas, não como venda zero. |
| 05:00–12:00 | 4–7 | EDA e cliente | Apresente o perfil comportamental anônimo por cartão, frequência observada, mix de produtos, horários e dia da semana. Na análise de picos, relacione faturamento e transações sem afirmar causalidade ou capacidade de prever a data do próximo pico. |
| 12:00–18:00 | 8–9 | Modelagem e baseline | Explique o alvo, as features temporais, as janelas de validação e a reserva do holdout. Mostre que a média por dia da semana teve o menor WAPE médio na validação. Em seguida, use o gráfico do holdout para discutir a limitação real: os picos continuam subestimados. |
| 18:00–20:00 | 10 | Candy Production | Separe explicitamente esta série da análise de Coffee Sales. Apresente tendência e variação mensal como EDA de um indicador, cuja unidade e base não estão documentadas. |
| 20:00–24:00 | 11 | Demonstração da plataforma | Navegue pela Home e Análise para mostrar os gráficos; passe pelo Laboratório e Previsão para mostrar comparação, backtest e limites; finalize com uma simulação operacional, deixando claro que depende de premissas manuais. |
| 24:00–26:00 | 12 | Arquitetura atual | Descreva o monólito local: Streamlit, módulos Python, CSVs, SQLite e artefatos versionados em arquivos. Diferencie o que está implementado do que ainda tem acoplamento ou é simulação. |
| 26:00–28:00 | 13 | Evolução para produção | Apresente o fluxo de referência como hipótese para discussão, não como infraestrutura pronta: BigQuery ou S3, Airflow, treinamento, API FastAPI em Docker e MLflow. Comente segurança, governança, telemetria e seleção da plataforma como requisitos de desenho. |
| 28:00–30:00 | — | Perguntas | Responda com evidências observadas, delimite o que os CSVs permitem concluir e registre como próximos passos os dados ou validações necessários. |

### Transições úteis

- **Dados para EDA:** “Antes de modelar, validei a unidade de análise e a cobertura; isso determinou o que era comparável.”
- **EDA para previsão:** “A EDA mostrou que o faturamento alto vem acompanhado de mais transações. A pergunta seguinte foi se esse padrão era previsível com o histórico disponível.”
- **Validação para demonstração:** “O resultado do modelo não é apresentado isoladamente: a plataforma permite inspecionar os gráficos, as métricas e as limitações.”
- **Produto atual para produção:** “O diagrama seguinte é uma proposta de evolução. Nenhum serviço de nuvem ou API mostrado ali está integrado ao MVP local.”

## Justificativa técnica dos modelos

### Por que a média por dia da semana ficou à frente?

- O baseline estima o faturamento pela média histórica do mesmo dia da semana. Ele é simples, interpretável e tem menos graus de liberdade do que os modelos não lineares.
- Nas três janelas temporais de validação, obteve WAPE médio de **36,51%**, ante **37,64%** do ElasticNet, **44,84%** do XGBoost e **44,44%** do Prophet. O critério observado favoreceu o baseline; complexidade adicional não melhorou o resultado.
- Como usa o padrão semanal observado, o baseline não depende de lags sequenciais da mesma maneira que os modelos com features defasadas. Isso é uma razão plausível para sua estabilidade relativa neste experimento, não uma prova de robustez geral a lacunas.
- Menor flexibilidade pode reduzir risco de sobreajuste numa série curta, mas os resultados disponíveis não demonstram que os modelos complexos efetivamente sobreajustaram. A conclusão defensável é que não superaram o baseline nas janelas avaliadas.
- Dias sem registros não foram convertidos em faturamento zero: são desconhecidos sem um calendário operacional. O tratamento de ausência precisa ser resolvido antes de afirmar robustez a dados descontínuos.
- O holdout final permaneceu separado da seleção. Nele, o baseline teve **WAPE 41,55%**, **MAE R$ 181,16** e **R² -0,4577**. Portanto, o melhor candidato relativo ainda tem desempenho limitado para uso operacional.

### Como foi reduzido o risco de vazamento de dados?

- Os dados diários são ordenados no tempo. A validação usa três janelas expansivas: cada fold treina no passado e avalia no período seguinte.
- As últimas 30 observações válidas foram reservadas como holdout final e não participam da escolha do campeão.
- Features defasadas são construídas com valores passados (`shift(1)` e `shift(7)`). A média móvel desloca a série antes do cálculo, evitando incluir o alvo do próprio dia.
- No backtest, as previsões são geradas recursivamente: para datas futuras do fold, previsões anteriores alimentam as features em vez dos valores reais futuros.
- Não foram usadas vendas, produtos ou meios de pagamento que só seriam conhecidos depois que o dia futuro terminasse.
- As janelas são contadas sobre observações diárias válidas; como há datas ausentes, elas não representam necessariamente intervalos consecutivos de calendário. Por isso, a leitura do resultado deve continuar explícita sobre cobertura e premissas operacionais.

### Por que o modelo não prevê os picos?

- Os dados fornecidos não contêm calendário de promoções, campanhas, eventos locais, feriados confirmados, clima, tráfego ou outros sinais antecedentes.
- O volume de transações diferencia dias de pico dos demais, mas esse volume é observado durante o próprio dia. Usá-lo como feature para prever antecipadamente o mesmo dia causaria vazamento.
- O conjunto é curto e contém datas sem registro. Sem saber se houve fechamento ou falha de registro, não é seguro preencher lacunas como zero ou inferir sazonalidade operacional.
- Assim, o modelo aprende o padrão médio disponível, mas não tem informação para antecipar quando um evento excepcional ocorrerá. A recomendação é apresentar picos como risco e cenário, não como datas previstas.

## Defesa sobre o uso de IA

### Resposta de aproximadamente 30 segundos

> “Usei IA como copiloto para acelerar implementação, revisão de alternativas e documentação, não para substituir as decisões do projeto. Eu defini o problema, os limites dos dados, o desenho da validação temporal, as métricas de comparação e os critérios de uso. As sugestões foram revisadas no código e confrontadas com os dados e os resultados; também rodei os testes automatizados e validei os fluxos relevantes. Para mim, a responsabilidade pela lógica, pela qualidade e pelas limitações apresentadas continua sendo minha.”

Use essa resposta somente na medida em que corresponda ao seu processo. Se perguntarem por uma decisão concreta, explique uma escolha verificável, como a separação do holdout, o uso de lags do passado ou a decisão de não tratar dias sem registro como venda zero.

## Checklist pré-apresentação

1. **PDF:** abra a versão final de 13 slides, confira a página inicial e deixe o arquivo pronto para compartilhar.
2. **Demo local:** inicie a aplicação com antecedência, percorra as abas que pretende mostrar e confira se os gráficos e o modelo carregam no ambiente usado na apresentação.
3. **Atualidade:** lembre que as vendas terminam em 23/03/2025; apresente as previsões como backtest histórico, não como recomendação atual.
4. **Privacidade e precisão:** não exponha identificadores de cartão; diferencie perfil comportamental de dados demográficos e Candy Production de vendas de confeitaria.
5. **Plano alternativo:** deixe capturas ou o PDF disponíveis caso a aplicação, o ambiente ou a conexão falhe; feche arquivos e notificações que não devam aparecer na tela.
