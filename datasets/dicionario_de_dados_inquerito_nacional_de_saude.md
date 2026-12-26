# Dicionário de Variáveis: Inquérito Nacional de Saúde (INS / EHIS)

Este dicionário descreve a totalidade das variáveis da base de dados do Inquérito Nacional de Saúde (harmonizado com o *European Health Interview Survey* - EHIS vaga 3 / INE), abrangendo identificadores, variáveis sociodemográficas, morbidade, capacidade funcional, cuidados de saúde, determinantes de saúde e apoio social.

---

## 1. Identificação, Desenho Amostral e Geografia

| Variável | Rótulo / Descrição | Tipo / Valores e Categorias |
| :--- | :--- | :--- |
| `PID` | Identificador individual | Numérico único |
| `HHID` | Identificador do agregado doméstico privado | Numérico único |
| `PROXY` | Tipo de resposta ao questionário | 1: Direta (o próprio respondeu); 2: Por procuração/terceiro (*proxy*) |
| `REFYEAR` | Ano de referência do inquérito | Numérico (ex.: 2019) |
| `REFMONTH` | Mês de realização da entrevista | Numérico (1 a 12) |
| `COUNTRY` | País de recolha dos dados | Código ISO (ex.: PT - Portugal) |
| `NUTS1` | Unidade territorial NUTS 1 | Continente, Região Autónoma dos Açores, Região Autónoma da Madeira |
| `REGION` | Região estatística de residência | Código regional oficial |
| `NUTS2_AG` | Unidade territorial NUTS 2 (agregada) | 1: Norte; 2: Centro; 3: AM Lisboa; 4: Alentejo; 5: Algarve; 6: RA Açores; 7: RA Madeira |
| `DEG_URB` | Grau de urbanização | 1: Área densamente povoada (cidades); 2: Área intermédia; 3: Área pouco povoada (rural) |

---

## 2. Perfil Sociodemográfico, Migração e Trabalho

| Variável | Rótulo / Descrição | Tipo / Valores e Categorias |
| :--- | :--- | :--- |
| `SEX` | Sexo biológico | 1: Homem; 2: Mulher |
| `AGE_RANGE` | Escalão etário | 15–24, 25–34, 35–44, 45–54, 55–64, 65–74, 75–84, 85+ |
| `BIRTHPLACE_COD` | País de nascimento do inquirido | Código de país (Nativo / UE / Fora da UE) |
| `CITIZEN_COD` | Nacionalidade / cidadania | Código de nacionalidade |
| `BIRTHPLACEFATH_COD`| País de nascimento do pai | Código de país |
| `BIRTHPLACEMOTH_COD`| País de nascimento da mãe | Código de país |
| `MARSTALEGAL` | Estado civil legal | 1: Solteiro; 2: Casado; 3: Viúvo; 4: Divorciado / Separado judicialmente |
| `PARTNERS` | Coabitação / união de facto | 1: Vive com cônjuge/companheiro; 2: Não vive com companheiro |
| `IN1` | Anos de residência no país (se nascido no estrangeiro) | Número de anos |
| `IN2` | Língua materna / principal falada em casa | Código de idioma |
| `IN3` | Nível de proficiência na língua nacional | 1: Fluente/Excelente; 2: Bom; 3: Razoável; 4: Fraco/Nulo |
| `IN4` | Presença de seguro de saúde complementar privado | 1: Sim; 2: Não |
| `HATLEVEL` | Nível de escolaridade completo mais elevado (ISCED 2011) | 0: Pré-escolar; 1: Básico 1º ciclo; 2: Básico 2º/3º ciclo; 3: Secundário; 5-8: Superior |
| `MAINSTAT` | Condição perante o trabalho (autopercebida) | 1: Empregado; 2: Desempregado; 3: Reformado; 4: Incapacitado; 5: Estudante; 6: Doméstico |
| `FT_PT` | Regime de trabalho (tempo completo / parcial) | 1: Tempo completo (*Full-time*); 2: Tempo parcial (*Part-time*) |
| `JOBSTAT_COD` | Estatuto no emprego principal | 1: Conta de outrem; 2: Conta própria c/ empregados; 3: Conta própria s/ empregados |
| `JOBISCO_COD` | Profissão habitual / principal (ISCO-08) | Grande grupo profissional (1 a 9) |
| `LOCNACE_COD` | Setor de atividade económica do empregador (NACE Rev. 2) | Letra/código da secção de atividade (A a U) |

---

## 3. Composição do Agregado Familiar e Rendimento

| Variável | Rótulo / Descrição | Tipo / Valores e Categorias |
| :--- | :--- | :--- |
| `HHNBPERS_COD` | Número total de pessoas no agregado familiar | Número de membros (codificado/agrupado se > 5) |
| `HHNBPERS_0_13_COD`| Número de crianças com 0 a 13 anos no agregado | Número de crianças (agrupado) |
| `HHTYPE` | Tipologia do agregado familiar | 1: Pessoa só; 2: Casal sem filhos; 3: Casal com filhos; 4: Monoparental; 5: Outro |
| `HH_ACT` | Número de pessoas ativas no agregado (trabalhadores/desempregados)| Contagem |
| `HH_INACT` | Número de pessoas economicamente inativas no agregado | Contagem |
| `HHINCOME` | Rendimento mensal líquido do agregado por adulto equivalente | Quintis de rendimento (1º ao 5º quintil) |
| `IN5` | Dificuldade do agregado em pagar despesas habituais de saúde | 1: Muito fácil; 2: Fácil; 3: Razoável; 4: Difícil; 5: Muito difícil |
| `IN6` | Dificuldade geral em chegar ao fim do mês com o rendimento | 1: Com muita facilidade ... 6: Com muita dificuldade |
| `IN7a` | Capacidade do agregado para pagar despesas dentárias | 1: Sim, sem dificuldade; 2: Com dificuldade; 3: Não suporta |
| `IN7b` | Capacidade para pagar medicamentos com receita médica | 1: Sim; 2: Não |
| `IN7c` | Capacidade para pagar consultas médicas | 1: Sim; 2: Não |
| `IN7d` | Capacidade para pagar tratamentos de fisioterapia/reabilitação | 1: Sim; 2: Não |
| `IN7e` | Capacidade para pagar óculos / próteses auditivas | 1: Sim; 2: Não |
| `IN7f` | Capacidade para suportar despesas imprevistas de saúde | 1: Sim; 2: Não |
| `IN7g` | Beneficiário de subsistema público de saúde (ADSE, etc.) | 1: Sim; 2: Não |
| `IN7h` | Isenção de taxas moderadoras no SNS | 1: Sim; 2: Não |

---

## 4. Estado Geral de Saúde e Morbilidade Crónica

| Variável | Rótulo / Descrição | Categorias / Unidade |
| :--- | :--- | :--- |
| `HS1` | Estado de saúde geral autopercebido | 1: Muito bom; 2: Bom; 3: Razoável; 4: Mau; 5: Muito mau |
| `HS2` | Existência de doença ou problema de saúde prolongado (≥ 6 meses) | 1: Sim; 2: Não |
| `HS3` | Limitação na realização de atividades diárias habituais (GALI) | 1: Severamente limitado; 2: Limitado, mas não severamente; 3: Não limitado |

### Doenças Crónicas Declaradas nos Últimos 12 Meses (`CD1A` – `CD1P`)
*Para cada condição: 1 = Sim (diagnosticada/ativa nos últimos 12 meses); 2 = Não.*

| Variável | Diagnóstico / Patologia Crónica |
| :--- | :--- |
| `CD1A` | Asma (incluindo asma alérgica) |
| `CD1B` | Bronquite crónica, enfisema ou doença pulmonar obstrutiva crónica (DPOC) |
| `CD1C` | Enfarte agudo do miocárdio ou consequências crónicas de enfarte |
| `CD1D` | Doença coronária ou angina de peito |
| `CD1E` | Hipertensão arterial |
| `CD1F` | Acidente vascular cerebral (AVC) ou sequelas de AVC |
| `CD1G` | Artrose (osteoartrite, desgaste articular) |
| `CD1H` | Dores lombares crónicas ou outros problemas crónicos na coluna lombar |
| `CD1I` | Dores cervicais crónicas ou problemas crónicos de pescoço/coluna cervical |
| `CD1J` | Diabetes mellitus |
| `CD1K` | Alergias crónicas (rinite alérgica, cutâneas, alimentares; exclui asma) |
| `CD1L` | Cirrose hepática |
| `CD1M` | Incontinência urinária ou problemas graves no controlo de urina |
| `CD1N` | Doença renal crónica (insuficiência renal) |
| `CD1O` | Depressão |
| `CD1P` | Outra doença crónica de longa duração não listada |
| `CD2` | Todas as doenças anteriores foram diagnosticadas por médico | 1: Sim; 2: Não |

---

## 5. Acidentes, Lesões e Absentismo Laboral

| Variável | Rótulo / Descrição | Tipo / Valores e Categorias |
| :--- | :--- | :--- |
| `AC1A` | Acidente de viação ocorrido nos últimos 12 meses com lesão física | 1: Sim; 2: Não |
| `AC1B` | Acidente de trabalho nos últimos 12 meses com lesão física | 1: Sim; 2: Não |
| `AC1C` | Acidente doméstico ou de lazer nos últimos 12 meses | 1: Sim; 2: Não |
| `AC2` | Cuidados médicos recebidos na sequência dos acidentes | 1: Internamento; 2: Consulta/Urgência; 3: Sem intervenção médica |
| `AC_IN1` | Lesão física com impedimento de atividade habitual por mais de 24h | 1: Sim; 2: Não |
| `AC_IN2` | Lesão resultou em internamento hospitalar | 1: Sim; 2: Não |
| `AW1` | Faltas ao trabalho nos últimos 12 meses devido a problemas de saúde | 1: Sim; 2: Não |
| `AW2_COD` | Número de dias de trabalho perdidos por motivos de saúde | Classes de dias (ex.: 1: 1–7 dias; 2: 8–14; 3: 15–30; 4: 31+ dias) |

---

## 6. Limitações Físicas, Sensoriais e Cognitivas (Módulo PL)

| Variável | Rótulo / Descrição | Categorias / Unidade |
| :--- | :--- | :--- |
| `PL1` | Uso habitual de óculos ou lentes de contacto | 1: Sim; 2: Não |
| `PL2` | Dificuldade em ver (mesmo com óculos/lentes) | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PL3` | Uso habitual de prótese / aparelho auditivo | 1: Sim; 2: Não |
| `PL4` | Dificuldade em ouvir uma conversa numa sala calma | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PL5` | Dificuldade em ouvir conversa com ruído de fundo | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `IN8` | Dificuldade na fala / articulação da linguagem oral | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PL6` | Dificuldade em caminhar 500 metros em terreno plano sem apoio | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `IN9` | Uso de canadianas, bengala ou cadeira de rodas | 1: Sim; 2: Não |
| `PL7` | Dificuldade em subir ou descer 12 degraus de escada | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PL8` | Dificuldade em agarrar ou manipular objetos pequenos com os dedos | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PL9_tot` | Dificuldade em fletir-se ou ajoelhar-se (indicador total) | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |

---

## 7. Atividades de Vida Diária (PC), Domésticas (HA) e Cuidados

| Variável | Atividade / Rótulo | Categorias de Resposta |
| :--- | :--- | :--- |
| `PC1A` | Dificuldade em alimentar-se sozinho | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PC1B` | Dificuldade em deitar/levantar da cama ou cadeira | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PC1C` | Dificuldade em vestir-se e despir-se | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PC1D` | Dificuldade em usar a retrete / sanitário | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PC1E` | Dificuldade em tomar banho sozinho (duche/banheira) | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `PC2` | Recebe habitualmente ajuda para cuidados pessoais (PC1) | 1: Sim; 2: Não |
| `PC3` | Necessita de receber ajuda (ou mais ajuda) para cuidados pessoais | 1: Sim; 2: Não |
| `IN15` | Quem presta a ajuda principal nos cuidados pessoais | 1: Família/Amigo; 2: Cuidador profissional/Serviço; 3: Ambos |
| `HA1A` | Dificuldade em preparar as suas próprias refeições | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA1B` | Dificuldade em fazer compras do dia a dia sozinho | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA1C` | Dificuldade em realizar tarefas domésticas ligeiras | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA1D` | Dificuldade em realizar tarefas domésticas pesadas | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA1E` | Dificuldade na gestão e toma da sua medicação | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA1F` | Dificuldade em tratar de assuntos administrativos/finanças | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA1G` | Dificuldade em utilizar o telefone / telemóvel | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue |
| `HA2` | Recebe habitualmente ajuda para atividades domésticas (HA1) | 1: Sim; 2: Não |
| `HA3` | Necessita de receber ajuda (ou mais ajuda) nas tarefas domésticas | 1: Sim; 2: Não |

---

## 8. Dor Física e Saúde Mental (PHQ-8)

| Variável | Rótulo / Item | Escala de Resposta |
| :--- | :--- | :--- |
| `PN1` | Intensidade da dor física corporal nas últimas 4 semanas | 1: Nenhuma; 2: Muito ligeira; 3: Ligeira; 4: Moderada; 5: Forte; 6: Muito forte |
| `PN2` | Interferência da dor nas tarefas e trabalho habitual | 1: De todo; 2: Pouco; 3: Moderadamente; 4: Bastante; 5: Extremamente |
| `MH1A` | Pouco interesse ou prazer em fazer as coisas (últimas 2 semanas) | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1B` | Sentir-se em baixo, deprimido ou sem esperança | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1C` | Dificuldade em adormecer, sono agitado ou dormir em excesso | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1D` | Cansaço ou falta de energia permanente | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1E` | Falta de apetite ou comer em excesso | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1F` | Sentir-se mal consigo próprio ou achar que desiludiu a família | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1G` | Dificuldade de concentração (ex.: ler jornal, ver TV) | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |
| `MH1H` | Lentidão no falar/mexer ou inquietação motora excessiva | 1: Nunca; 2: Vários dias; 3: Mais de metade dos dias; 4: Quase todos os dias |

---

## 9. Cuidados Hospitalares e Ambulatórios

| Variável | Rótulo / Descrição | Tipo / Categorias |
| :--- | :--- | :--- |
| `HO12_COD`| Número de noites de internamento hospitalar nos últimos 12 meses | 0: Nenhuma; 1–99: Noites internado (agrupado em escalões) |
| `HO34_COD`| Número de episódios em hospital de dia nos últimos 12 meses | 0: Nenhum; 1+: Número de sessões |
| `AM1` | Última vez que consultou dentista, estomatologista ou ortodontista | 1: Há < 12 meses; 2: Há 1 a 2 anos; 3: Há ≥ 2 anos; 4: Nunca |
| `IN16` | Motivo da última consulta no dentista | 1: Rotina/Prevenção; 2: Tratamento urgente; 3: Tratamento continuado |
| `IN17` | Setor da última consulta dentária | 1: SNS público; 2: Setor privado; 3: Setor social/misericórdias |
| `IN18` | Despesa direta suportada na última consulta dentária | 1: Totalmente gratuita; 2: Copagamento parcial; 3: Paga por inteiro |
| `AM2` | Última consulta com médico de família / clínica geral (MF/MGF) | 1: Há < 12 meses; 2: Há 1 a 2 anos; 3: Há ≥ 2 anos; 4: Nunca |
| `AM3` | Número de consultas de MGF nas últimas 4 semanas | Contagem (0, 1, 2, ...) |
| `AM4` | Última consulta com médico especialista (exceto MGF/dentista) | 1: Há < 12 meses; 2: Há 1 a 2 anos; 3: Há ≥ 2 anos; 4: Nunca |
| `AM5` | Número de consultas com médicos especialistas nas últimas 4 semanas | Contagem |
| `AM6A` | Consulta com psicólogo, psicoterapeuta ou psiquiatra nos últimos 12 meses | 1: Sim; 2: Não |
| `AM6B` | Consulta com fisioterapeuta nos últimos 12 meses | 1: Sim; 2: Não |
| `AM7` | Utilização de serviços de apoio domiciliário de saúde/enfermagem | 1: Sim; 2: Não |
| `IN60` | Consulta de enfermagem no centro de saúde/hospital nos últimos 12 meses | 1: Sim; 2: Não |
| `IN61` | Número de consultas de enfermagem nas últimas 4 semanas | Contagem |
| `IN62` | Recurso ao serviço de urgência hospitalar nos últimos 12 meses | 1: Sim; 2: Não |

---

## 10. Consumo de Medicamentos

| Variável | Rótulo / Descrição | Tipo / Valores |
| :--- | :--- | :--- |
| `MD1` | Tomou medicamentos com receita médica nas últimas 2 semanas | 1: Sim; 2: Não |
| `MD2` | Tomou medicamentos não sujeitos a receita médica nas últimas 2 semanas | 1: Sim; 2: Não |
| `IN63` | Medicamentos tomados para hipertensão arterial | 1: Sim; 2: Não |
| `IN64` | Medicamentos ou insulina para controlo da diabetes | 1: Sim; 2: Não |
| `IN65` | Medicamentos para redução do colesterol | 1: Sim; 2: Não |
| `IN66` | Tranquilizantes, sedativos, antidepressivos ou indutores de sono | 1: Sim; 2: Não |

---

## 11. Cuidados Preventivos (Rastreios, Vacinas, Parâmetros)

| Variável | Exame Preventivo / Rastreio | Frequência / Resposta |
| :--- | :--- | :--- |
| `PA1` | Última vez que mediu a tensão arterial por profissional | 1: Há < 1 ano; 2: Há 1–3 anos; 3: Há 3–5 anos; 4: Há 5+ anos; 5: Nunca |
| `IN19` | Tensão arterial avaliada na farmácia ou em domicílio | 1: Sim; 2: Não |
| `PA2` | Última vez que mediu o nível de colesterol no sangue | 1: Há < 1 ano; 2: Há 1–3 anos; 3: Há 3–5 anos; 4: Há 5+ anos; 5: Nunca |
| `PA3` | Última vez que mediu a glicemia (açúcar no sangue) | 1: Há < 1 ano; 2: Há 1–3 anos; 3: Há 3–5 anos; 4: Há 5+ anos; 5: Nunca |
| `PA4` | Última vacina contra a gripe sazonal | 1: No último outono/inverno; 2: Há mais tempo; 3: Nunca |
| `PA5` | Última mamografia realizada (mulheres) | 1: Há < 2 anos; 2: Há 2–3 anos; 3: Há mais tempo; 4: Nunca |
| `PA6` | Último rastreio do cancro do colo do útero (Papanicolau / HPV) | 1: Há < 2 anos; 2: Há 2–3 anos; 3: Há 3–5 anos; 4: Há mais tempo; 5: Nunca |
| `PA7_NAC` | Rastreio de cancro colorretal: pesquisa de sangue oculto nas fezes | 1: Há < 2 anos; 2: Há mais tempo; 3: Nunca |
| `PA8_NAC` | Rastreio de cancro colorretal: colonoscopia | 1: Há < 5 anos; 2: Há 5–10 anos; 3: Há mais tempo; 4: Nunca |

---

## 12. Saúde Oral

| Variável | Indicador de Saúde Oral | Categorias / Unidade |
| :--- | :--- | :--- |
| `NT1` | Número de dentes naturais que ainda conserva | 1: Todos; 2: Quase todos (falta de 1–5); 3: Menos de metade; 4: Nenhum |
| `NT2` | Uso de prótese dentária (dentadura, ponte, implantes) | 1: Sim; 2: Não |
| `IN20` | Uso de prótese dentária removível total superior | 1: Sim; 2: Não |
| `IN21` | Uso de prótese dentária removível total inferior | 1: Sim; 2: Não |
| `IN22` | Uso de prótese removível parcial | 1: Sim; 2: Não |
| `IN23` | Presença de prótese fixa ou implantes | 1: Sim; 2: Não |
| `IN24` | Dificuldade em mastigar alimentos sólidos duros | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue mastigar |
| `NT3` | Dores ou desconforto frequente na boca/dentes | 1: Nunca; 2: Raramente; 3: Às vezes; 4: Frequentemente |
| `IN25` | Sangramento habitual das gengivas durante a escovagem | 1: Sim; 2: Não |
| `IN26` | Frequência de escovagem dentária | 1: ≥ 2 vezes/dia; 2: 1 vez/dia; 3: Menos de 1 vez/dia; 4: Não escova |
| `IN27` | Utilização de fio dentário ou fita interdentária | 1: Diariamente; 2: Semanalmente; 3: Ocasionalmente; 4: Nunca |
| `IN28` | Uso de elixir / colutório oral | 1: Sim; 2: Não |

---

## 13. Necessidades Não Satisfeitas de Cuidados de Saúde (*Unmet Needs*)

| Variável | Rótulo / Motivo | Resposta |
| :--- | :--- | :--- |
| `UN1A` | Necessidade não satisfeita de cuidados médicos por tempo de espera excessivo | 1: Sim; 2: Não |
| `UN1B` | Necessidade não satisfeita de cuidados médicos por distância/falta de transporte | 1: Sim; 2: Não |
| `UN2A` | Necessidade de cuidados médicos não satisfeita por razões financeiras (muito caros) | 1: Sim; 2: Não |
| `UN2B` | Necessidade de cuidados dentários não satisfeita por razões financeiras | 1: Sim; 2: Não |
| `UN2C` | Necessidade de medicamentos prescritos não satisfeita por razões financeiras | 1: Sim; 2: Não |
| `UN2D` | Necessidade de apoio de saúde mental não satisfeita por razões financeiras | 1: Sim; 2: Não |

---

## 14. Antropometria e Atividade Física

| Variável | Rótulo / Descrição | Tipo / Valores e Unidade |
| :--- | :--- | :--- |
| `BM1` | Altura do inquirido (sem calçado) | Centímetros (cm) |
| `BM2` | Peso corporal do inquirido (sem roupa grossa) | Quilogramas (kg) |
| `PE1` | Esforço físico predominante no posto de trabalho | 1: Sentado; 2: Em pé grande parte do tempo; 3: Esforço moderado/andar muito; 4: Trabalho físico pesado |
| `PE2` | Dias por semana em que caminha pelo menos 10 min a pé para deslocações | 0 a 7 dias |
| `PE3` | Tempo diário gasto a caminhar em deslocações num dia típico | Minutos por dia |
| `PE4` | Dias por semana em que anda de bicicleta pelo menos 10 min em deslocações | 0 a 7 dias |
| `PE5` | Tempo diário gasto a andar de bicicleta em deslocações | Minutos por dia |
| `PE6` | Dias por semana dedicados a atividades desportivas, fitness ou lazer | 0 a 7 dias |
| `PE7` | Tempo semanal total dedicado a desporto e exercício | Minutos por semana |
| `PE8` | Dias por semana com exercícios de fortalecimento muscular | 0 a 7 dias |
| `PE9` | Tempo diário habitual passado sentado num dia normal | Horas e minutos por dia |
| `IN29` | Prática de caminhada com intensidade recreativa nos tempos livres | 1: Sim; 2: Não |
| `IN30` | Frequência semanal de corrida / jogging | Dias por semana |
| `IN31` | Frequência de ciclismo de lazer ou montanha | Dias por semana |
| `IN32` | Frequência de natação | Dias por semana |
| `IN33` | Frequência de frequência de ginásio / musculação | Dias por semana |
| `IN34` | Frequência de aulas de grupo de fitness / hidroginástica | Dias por semana |
| `IN35` | Prática de desportos coletivos (futebol, basquete, etc.) | 1: Sim; 2: Não |
| `IN36` | Prática de desportos de raquete (ténis, padel, etc.) | 1: Sim; 2: Não |
| `IN37` | Prática de dança / expressão corporal recreativa | 1: Sim; 2: Não |
| `IN38` | Prática de yoga, pilates ou alongamentos | 1: Sim; 2: Não |
| `IN39` | Trabalho de jardinagem ou horta nos tempos livres | 1: Sim; 2: Não |
| `IN40` | Realização de bricolage ou reparações domésticas ativas | 1: Sim; 2: Não |
| `IN41` | Passear animais de companhia regularmente | 1: Sim; 2: Não |
| `IN42` | Utilização de escadas em vez de elevador no quotidiano | 1: Frequentemente; 2: Às vezes; 3: Raramente/Nunca |

---

## 15. Hábitos Alimentares e Nutrição

| Variável | Rótulo / Item Alimentar | Categorias / Unidade |
| :--- | :--- | :--- |
| `DH1` | Frequência de consumo de fruta fresca ou cozinhada (excl. sumos) | 1: ≥ 2 vezes/dia; 2: 1 vez/dia; 3: 4–6 vezes/sem; 4: 1–3 vezes/sem; 5: < 1 vez/sem; 6: Nunca |
| `DH2` | Porções de fruta consumidas num dia típico | Número de peças/porções |
| `DH3` | Frequência de consumo de legumes, verduras ou saladas (excl. batatas) | 1: ≥ 2 vezes/dia; 2: 1 vez/dia; 3: 4–6 vezes/sem; 4: 1–3 vezes/sem; 5: < 1 vez/sem; 6: Nunca |
| `DH4` | Porções de legumes ou salada consumidas por dia | Número de porções |
| `DH5` | Frequência de consumo de sumos de fruta 100% naturais | 1: ≥ 1 vez/dia; 2: 4–6 vezes/sem; 3: 1–3 vezes/sem; 4: < 1 vez/sem; 5: Nunca |
| `DH6` | Frequência de consumo de refrigerantes e bebidas açucaradas | 1: ≥ 1 vez/dia; 2: 4–6 vezes/sem; 3: 1–3 vezes/sem; 4: < 1 vez/sem; 5: Nunca |
| `IN68` | Frequência de consumo de sopa de legumes | 1: Diariamente; 2: Várias vezes por semana; 3: Ocasionalmente; 4: Nunca |
| `IN69` | Frequência de consumo de peixe fresco ou congelado | Vezes por semana |
| `IN70` | Frequência de consumo de carne vermelha (porco, vaca, borrego) | Vezes por semana |
| `IN71` | Frequência de consumo de doces industriais, bolos e pastelaria | Vezes por semana |

---

## 16. Consumo de Tabaco e Exposição ao Fumo

| Variável | Rótulo / Descrição | Tipo / Valores |
| :--- | :--- | :--- |
| `IN43` | Condição tabágica atual do indivíduo | 1: Fuma diariamente; 2: Fuma ocasionalmente; 3: Ex-fumador; 4: Nunca fumou |
| `IN44` | Consumo diário de tabaco convencional (cigarros manufacturados) | 1: Sim; 2: Não |
| `SK2` | Número médio de cigarros fumados por dia (fumadores diários) | Número de cigarros |
| `SK3` | Frequência de fumo em fumadores ocasionais | 1: Pelo menos semanalmente; 2: Menos de semanalmente |
| `IN45` | Idade em que iniciou o consumo regular/diário de tabaco | Anos de idade |
| `IN461` | Tipo de produto consumido: cigarros de pacote manufacturados | 1: Sim; 2: Não |
| `IN462` | Tipo de produto: tabaco de enrolar / grama | 1: Sim; 2: Não |
| `IN463` | Tipo de produto: charutos / cigarrilhas | 1: Sim; 2: Não |
| `IN464` | Tipo de produto: cachimbo | 1: Sim; 2: Não |
| `IN465` | Tipo de produto: cachimbo de água / shisha | 1: Sim; 2: Não |
| `IN466` | Tipo de produto: cigarros eletrónicos (vape com nicotina) | 1: Sim; 2: Não |
| `IN467` | Tipo de produto: tabaco aquecido (ex.: IQOS) | 1: Sim; 2: Não |
| `IN47` | Tentativas sérias de cessação tabágica nos últimos 12 meses | 1: Sim; 2: Não |
| `SK6` | Exposição regular ao fumo de tabaco de terceiros em espaços fechados | 1: Sim; 2: Não (ou horas por dia) |
| `SK5` | Número de anos decorridos desde que deixou de fumar (ex-fumadores) | Anos |
| `IN49` | Convivência em domicílio com outros fumadores ativos | 1: Sim; 2: Não |

---

## 17. Consumo de Bebidas Alcoólicas

| Variável | Rótulo / Indicador | Categorias / Unidade |
| :--- | :--- | :--- |
| `AL1` | Frequência de consumo de qualquer bebida alcoólica nos últimos 12 meses | 1: Todos os dias; 2: 5–6 dias/sem; 3: 3–4 dias/sem; 4: 1–2 dias/sem; 5: 2–3 dias/mês; 6: 1 dia/mês; 7: < 1 dia/mês; 8: Nunca |
| `AL2` | Consumo episódico excessivo (*binge drinking*: ≥ 6 bebidas numa única ocasião)| 1: Diariamente/quase; 2: Semanalmente; 3: Mensalmente; 4: Menos de 1x/mês; 5: Nunca |
| `AL3` | Frequência e volume de consumo de cerveja nos últimos 7 dias | Dias de consumo e nº de copos (20cl/33cl) |
| `AL4` | Frequência e volume de consumo de vinho nos últimos 7 dias | Dias de consumo e nº de copos/garrafas |
| `AL5` | Frequência e volume de consumo de bebidas espirituosas / destilados | Dias de consumo e nº de doses/shots |
| `AL6` | Número máximo de bebidas alcoólicas ingeridas num só dia na última semana | Quantidade em bebidas padrão |
| `IN50` | Frequência de consumo de álcool durante as refeições principais | 1: Sempre; 2: Na maioria; 3: Às vezes; 4: Nunca às refeições |
| `IN51` | Frequência de consumo de bebidas alcoólicas fora das refeições | 1: Frequentemente; 2: Às vezes; 3: Raramente; 4: Nunca |
| `IN52` | Consumo de sidras ou refrigerantes alcoólicos (*alcopops*) | 1: Sim; 2: Não |
| `IN53` | Já sentiu que devia diminuir o consumo de álcool (critério CAGE) | 1: Sim; 2: Não |
| `IN54` | Já foi criticado por outras pessoas pelo seu modo de beber | 1: Sim; 2: Não |

---

## 18. Suporte Social e Prestação Informal de Cuidados

| Variável | Rótulo / Dimensão | Níveis de Resposta |
| :--- | :--- | :--- |
| `SS1` | Número de pessoas próximas com quem pode contar em problemas graves | 1: Nenhuma; 2: 1 ou 2 pessoas; 3: 3 a 5 pessoas; 4: 6 ou mais pessoas |
| `SS2` | Grau de interesse e preocupação demonstrado pelos outros no que faz | 1: Nenhum; 2: Pouco; 3: Algum; 4: Muito interesse |
| `SS3` | Facilidade em obter ajuda prática dos vizinhos em caso de necessidade | 1: Muito fácil; 2: Fácil; 3: Possível; 4: Difícil; 5: Muito difícil |
| `IC1` | Prestação de cuidados informais regulares a pessoa com dependência/doença | 1: Sim; 2: Não |
| `IC2` | Grau de parentesco/relação com a pessoa cuidada | 1: Membro do agregado familiar; 2: Familiar fora do agregado; 3: Amigo/vizinho |
| `IC3` | Número de horas semanais dedicadas à prestação de cuidados informais | 1: < 10 horas/semana; 2: 10–19 horas; 3: 20+ horas/semana |

---

## 19. Módulos Complementares Nacionais (IN)

| Variável | Rótulo / Âmbito Temático | Categorias / Descrição |
| :--- | :--- | :--- |
| `IN10` | Diagnóstico de incapacidade / atestado médico de incapacidade multiuso | 1: Sim; 2: Não |
| `IN11` | Grau de incapacidade global atribuído pelo atestado médico | Percentagem de incapacidade (ex.: < 60%, ≥ 60%) |
| `IN12` | Existência de barreiras arquitetónicas de acesso ao próprio domicílio | 1: Sim; 2: Não |
| `IN13` | Dificuldade em utilizar os transportes públicos por razões de saúde | 1: Nenhuma; 2: Alguma; 3: Muita; 4: Não consegue utilizar |
| `IN14` | Necessidade de adaptações na residência devido a limitações funcionais | 1: Sim; 2: Não |
| `IN55` | Participação regular em associações desportivas, culturais ou recreativas | 1: Sim; 2: Não |
| `IN56` | Participação regular em atividades de voluntariado comunitário | 1: Sim; 2: Não |
| `IN57` | Frequência de contacto (presencial, telefone, online) com familiares fora de casa | 1: Diariamente; 2: Semanalmente; 3: Mensalmente; 4: Raramente |
| `IN59` | Sentimento de solidão no quotidiano | 1: Nunca; 2: Raramente; 3: Às vezes; 4: Na maior parte do tempo; 5: Sempre |
| `IN67` | Tomou antibióticos orais nos últimos 12 meses | 1: Sim; 2: Não |