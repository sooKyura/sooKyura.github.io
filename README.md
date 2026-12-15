# UNIVERSITA' DEGLI STUDI DELL'INSUBRIA DIPARTIMENTO DI SCIENZE TEORICHE E APPLICATE CORSO DI STUDIO IN INFORMATICA
![InsubriaPhoto](./image/InsubriaPhoto.jpeg)

# ActiveGame – Inferenza esplicita vs PosteriorNet

Relatore: Dott. Jesús Cevallos

Correlatore: Prof.ssa Alessandra Rizzardi

Candidato 

Davide Bilora

Matricola n. 757011

## Indice

## Introduzione

Questo lavoro mette a confronto due modi di realizzare un agente basato sull'**Active Inference**, un framework in cui l'agente mantiene una credenza probabilistica sullo stato del mondo e sceglie le azioni minimizzando l'Expected Free Energy (EFE), bilanciando la raccolta di informazione e il raggiungimento dei propri obiettivi. I due metodi usano lo stesso criterio decisionale, ma differiscono nel modo in cui l'agente costruisce la propria credenza. Nel primo, l'**inferenza esplicita**, la credenza viene aggiornata con il teorema di Bayes a partire da un modello del mondo scritto a mano: è un approccio trasparente e controllabile, ma richiede di conoscere in anticipo come funziona l'ambiente. Nel secondo, l'**inferenza ammortizzata**, una rete neurale (PosteriorNet) impara a stimare direttamente la credenza a partire dalle osservazioni: è più flessibile e veloce in esecuzione, ma necessita di una fase di apprendimento ed è meno interpretabile.

I due metodi seguono il caso di studio di una tesi precedente, in cui l'agente controllava un drone (UAV) esposto a sensori rumorosi e ad anomalie. In questo lavoro lo stesso schema è stato trasferito in un **gioco**, una versione di Snake con ostacoli in cui il serpente non vede la mela, ma deve capire dove si trova usando un "olfatto" sempre disponibile ma poco affidabile e un "radar" preciso ma costoso. Il gioco conserva tutti gli elementi del caso originale (uno stato nascosto, osservazioni rumorose e parziali, un'azione per raccogliere informazione e un vincolo di risorsa), ma rende il comportamento dell'agente **visibile**: chi osserva può vedere passo dopo passo cosa il serpente percepisce, cosa crede e perché sceglie una certa mossa.

L'obiettivo del lavoro è quindi duplice. Da un lato, implementare i due metodi e confrontarli sperimentalmente, osservando come gestiscono l'incertezza, quando scelgono di raccogliere informazione e quanto la fase di apprendimento della rete influisce sulle prestazioni. Dall'altro, realizzare un'applicazione web, pubblicata su GitHub Pages, che mostri questi comportamenti in modo interattivo e comprensibile anche a chi non conosce la teoria.

## Capitolo 1: Impostazione del lavoro e quadro sperimentale


### 1.1 Dal caso di studio UAV al gioco

L'inizio di questo lavoro è la tesi "un caso di studio in contesto UAV" di Aleksandar Kastratovic, in cui un agente di Active Inference controlla un drone (UAV). Il drone deve capire in quale regime operativo si trova (normale, perturbazione o surriscaldamento) a partire da una vibrazione sempre misurata ma ambigua, e può attivare un sensore di temperatura, più informativo ma costoso, per chiarire la situazione prima di intervenire con il raffreddamento.

Per rendere visibile il comportamento dell'agente, questo schema è stato trasferito in un gioco. La scelta è caduta su **Snake** per tre motivi:

- È un gioco noto a tutti, quindi chi osserva non deve imparare regole nuove e può concentrarsi sulle scelte dell'agente;
- Si svolge su una griglia con mosse discrete, adatta a un modello con stati e azioni discreti come quello della tesi di riferimento;
- Si presta in modo naturale a un problema di **osservabilità parziale**: basta che il serpente non veda la mela per trasformare il gioco in un problema di inferenza, in cui l'agente deve capire dove si trova il suo obiettivo.

Nel gioco il serpente, quindi, **non vede la mela**. Per capire dove si trova dispone di due sensori: un **olfatto**, sempre attivo ma poco affidabile, e un **radar**, molto preciso ma utilizzabile solo su richiesta e a costo di energia. La [Tabella 1.1](#tabella-11) mostra come ogni elemento del caso del drone trova il suo corrispondente nel gioco.

<a id="tabella-11"></a>

| Elemento | Drone (tesi di riferimento) | Serpente (questo lavoro) |
|---|---|---|
| **Stato nascosto** | regime operativo: normale, perturbazione, surriscaldamento | direzione della mela rispetto alla testa: su, giù, sinistra, destra |
| **Osservazione sempre disponibile** | vibrazione, rumorosa e ambigua | olfatto, corretto il 55% delle volte |
| **Osservazione su richiesta** | temperatura, solo dopo il sensing | radar, corretto il 95% delle volte, solo nel passo dopo l'attivazione |
| **Azione epistemica** | attivare il sensore di temperatura | attivare il radar (il serpente prosegue dritto e "scansiona") |
| **Azioni pragmatiche** | attivare il raffreddamento | muoversi su, giù, sinistra o destra |
| **Preferenze** | osservazioni vicine ai valori nominali | sentire la mela davanti a sé |
| **Vincolo di risorsa** | batteria, consumata dalle azioni | energia, consumata dal radar e ricaricata mangiando una mela |
| **Vincoli fisici** | batteria applicata dopo la decisione | muri e ostacoli applicati dopo la decisione |

*Tabella 1.1 – Corrispondenza tra il caso di studio del drone e il gioco*

La traduzione conserva tutti gli elementi che rendono interessante il problema originale: uno stato che l'agente non può osservare direttamente, osservazioni rumorose e parziali, un'azione che serve solo a raccogliere informazione e un costo che impedisce di usarla sempre. In questo modo l'agente si trova davanti allo stesso dilemma del drone: **informarsi prima di agire o agire subito con le informazioni che ha**.

Cambiano invece alcuni aspetti tecnici del modello. Le osservazioni del serpente sono **categorie** (una delle quattro direzioni) e non grandezze continue come vibrazione e temperatura: la likelihood si descrive quindi con tabelle di probabilità invece che con distribuzioni gaussiane. Inoltre, al posto di un'unica azione correttiva, il serpente ha quattro mosse, che cambiano in modi diversi la posizione relativa della mela. I due metodi di inferenza e il criterio decisionale basato sull'EFE, invece, restano **identici** a quelli della tesi di riferimento: cambia solo il problema a cui vengono applicati, non il modo in cui funzionano.


### 1.2 Architettura del sistema e ciclo di interazione

Come nella tesi di riferimento, il sistema è diviso in tre moduli concettualmente distinti: il **mondo**, l'**agente** e l'**attuatore**. Questa separazione serve a distinguere ciò che accade davvero nel gioco da ciò che l'agente crede e decide: l'agente non ha mai accesso diretto allo stato del gioco, ma solo alle osservazioni che il mondo gli fornisce.

**Il mondo** è il gioco vero e proprio: la griglia, il serpente, la mela, gli ostacoli e l'energia. Conosce la posizione reale della mela e, a ogni passo, genera le osservazioni tramite il **modulo sensoriale**: l'olfatto, sempre presente, e il radar, solo se è stato attivato nel passo precedente. Il radar è *one-shot*: dopo una lettura si spegne e va riattivato.

**L'agente** riceve le osservazioni e svolge due compiti:
- **aggiorna la propria credenza** q(s) su dove si trovi la mela. È qui che i due metodi si differenziano: il primo metodo utilizza l'aggiornamento Bayesiano esplicito mentre il secondo metodo utilizza la PosteriorNet;
- **sceglie l'azione** valutando l'Expected Free Energy di ciascuna delle cinque azioni possibili (quattro mosse e il radar). Questo passo è identico per entrambi i metodi.

**L'attuatore** riceve l'azione scelta e la applica al mondo. Prima di farlo controlla i **vincoli fisici**: se l'agente sceglie il radar senza avere abbastanza energia, il serpente prosegue dritto senza scansionare; se la mossa scelta porterebbe contro un muro, un ostacolo o il proprio corpo, viene eseguita la mossa successiva nell'ordine di preferenza dell'agente. Come nella tesi di riferimento, i vincoli sono applicati **dopo** la decisione, così il criterio decisionale resta lo stesso per entrambi i metodi e i limiti fisici restano una proprietà del mondo.

A ogni passo del gioco il ciclo di interazione si svolge così:

1. il mondo produce un'osservazione o<sub>t</sub> tramite il modulo sensoriale;
2. l'agente aggiorna la propria credenza q(s<sub>t</sub>) a partire da o<sub>t</sub> e dalla mossa precedente;
3. l'agente calcola l'EFE di ogni azione e sceglie quella con valore minimo;
4. l'attuatore applica i vincoli fisici ed esegue l'azione: il serpente si muove, consuma energia se ha usato il radar e, se raggiunge la mela, la mangia e ricarica l'energia;
5. il ciclo riprende dal punto 1 con la nuova posizione.

Quando il serpente mangia la mela o va KO, la mela viene riposizionata e la credenza dell'agente riparte dalla distribuzione uniforme, cioè dal 25% per ogni direzione. Nel caso di KO la partita ricomincia, ma l'agente resta lo stesso: in questo modo la PosteriorNet non dimentica ciò che ha imparato nelle partite precedenti.

Questa struttura rende esplicito il ruolo di ogni componente e permette di interpretare correttamente sia le grandezze legate all'inferenza (credenza, entropia, VFE) sia le scelte dell'agente (azioni guidate dall'EFE). Nel sito, il pannello laterale mostra proprio questi passaggi in tempo reale: *cosa sente* il serpente (passo 1), *cosa crede* (passo 2), *cosa decide* e *perché* (passi 3 e 4).
