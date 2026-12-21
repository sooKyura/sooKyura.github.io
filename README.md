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

Questo lavoro mette a confronto due modi di realizzare un agente basato sull'**Active Inference**, teorico nel quale l'agente mantiene una credenza probabilistica sullo stato del mondo e seleziona le proprie azioni minimizzando l'Expected Free Energy (EFE), così da bilanciare l'acquisizione di informazione con il raggiungimento dei propri obiettivi. Entrambe le modalità adottano il medesimo criterio decisionale e si distinguono per il modo in cui l'agente costruisce la propria credenza. Nel primo caso, quello dell'inferenza esplicita, la credenza viene aggiornata mediante il teorema di Bayes a partire da un modello del mondo definito dal progettista; si tratta di un approccio trasparente e facilmente controllabile, che tuttavia presuppone una conoscenza preventiva del funzionamento dell'ambiente. Nel secondo caso, quello dell'inferenza ammortizzata, una rete neurale denominata PosteriorNet apprende a stimare direttamente la credenza a partire dalle osservazioni; l'approccio risulta più flessibile e rapido in fase di esecuzione, ma richiede una fase di addestramento e offre una minore interpretabilità.

I due metodi riprendono il caso di studio di una tesi precedente, nella quale un agente era incaricato del controllo di un drone (UAV) soggetto a sensori rumorosi e a condizioni anomale. In questo lavoro il medesimo schema è stato trasposto in un contesto ludico, una variante del gioco Snake con ostacoli in cui il serpente non vede la mela e deve dedurne la posizione servendosi di **un "olfatto"**, sempre disponibile ma poco affidabile, e di **un "radar"**, preciso ma oneroso. Il gioco mantiene gli elementi essenziali del caso originale, ossia uno stato non direttamente osservabile, osservazioni rumorose e parziali, un'azione dedicata alla raccolta di informazione e un vincolo sulle risorse, e permette in più di rendere visibile il comportamento dell'agente: l'osservatore può seguire passo dopo passo ciò che il serpente percepisce, ciò che crede e le ragioni per cui sceglie una determinata mossa.

Gli obiettivi del lavoro sono due. Il primo consiste nell'implementare i due metodi e nel confrontarli sperimentalmente, analizzando il modo in cui gestiscono l'incertezza, le circostanze in cui scelgono di raccogliere informazione e l'effetto della fase di apprendimento della rete sulle prestazioni. Il secondo consiste nella realizzazione di un'applicazione web, pubblicata tramite GitHub Pages, che illustri tali comportamenti in forma interattiva e accessibile anche a chi non abbia familiarità con la teoria.


## Capitolo 1: Impostazione del lavoro e quadro sperimentale


### 1.1 Dal caso di studio UAV al gioco

Il punto di partenza del lavoro è la tesi Structural Inductive Biases per la cyberdefence: un caso di studio in contesto UAV, nella quale un agente di Active Inference controlla un drone. Il drone deve riconoscere il proprio regime operativo (normale, perturbazione o surriscaldamento) a partire da una misura di vibrazione sempre disponibile ma ambigua, e ha la possibilità di attivare un sensore di temperatura, più informativo ma costoso, per chiarire la situazione prima di intervenire con il sistema di raffreddamento.

Allo scopo di rendere osservabile il comportamento dell'agente, questo schema è stato trasferito in un gioco, e la scelta è ricaduta su Snake per diverse ragioni. Si tratta anzitutto di un gioco ampiamente conosciuto, il che consente all'osservatore di concentrarsi sulle decisioni dell'agente senza dover apprendere regole nuove. Il gioco si svolge inoltre su una griglia con mosse discrete, una caratteristica che si adatta bene a un modello con stati e azioni discreti come quello della tesi di riferimento. Infine, Snake si presta in modo naturale a un problema di osservabilità parziale: è sufficiente impedire al serpente di vedere la mela perché il gioco diventi un problema di inferenza, nel quale l'agente deve stimare la posizione del proprio obiettivo.

Nel gioco, dunque, il serpente **non vede la mela** e per localizzarla dispone di due sensori: **un olfatto**, sempre attivo ma poco affidabile, e **un radar**, molto preciso ma utilizzabile soltanto su richiesta e a fronte di un consumo di energia. 

La [Tabella 1.1](#tabella-11) riporta la corrispondenza tra gli elementi del caso di studio del drone e quelli del gioco.

<a id="tabella-11"></a>

| Elemento | Drone (tesi di riferimento) | Serpente (Snake) |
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

La trasposizione conserva gli aspetti che rendono interessante il problema originale: uno stato che l'agente non può osservare direttamente, osservazioni rumorose e parziali, un'azione il cui unico scopo è raccogliere informazione e un costo che ne limita l'impiego. L'agente si trova così di fronte allo stesso dilemma del drone, ovvero **se informarsi prima di agire oppure agire immediatamente sulla base delle informazioni di cui dispone**.

Alcuni aspetti tecnici del modello, invece, cambiano. Le osservazioni del serpente sono categoriche, in quanto ciascun sensore restituisce una delle quattro direzioni, mentre nel caso del drone vibrazione e temperatura erano grandezze continue; di conseguenza la likelihood viene descritta mediante tabelle di probabilità anziché mediante distribuzioni gaussiane. Inoltre, al posto di un'unica azione correttiva, il serpente dispone di quattro mosse, ciascuna delle quali modifica in modo diverso la posizione relativa della mela. Restano invece invariati i due metodi di inferenza e il criterio decisionale basato sull'EFE: a cambiare è il problema a cui vengono applicati, mentre il loro funzionamento rimane quello della tesi di riferimento.


### 1.2 Architettura del sistema e ciclo di interazione

Analogamente a quanto avviene nella tesi di riferimento, il sistema è organizzato in tre moduli concettualmente distinti: **il mondo**, **l'agente** e **l'attuatore**. Tale separazione consente di distinguere ciò che accade effettivamente nel gioco da ciò che l'agente crede e decide, poiché l'agente non accede mai direttamente allo stato del gioco ma soltanto alle osservazioni che il mondo gli fornisce.

**Il mondo** corrisponde al gioco vero e proprio e comprende la griglia, il serpente, la mela, gli ostacoli e l'energia disponibile. Esso conosce la posizione reale della mela e, a ogni passo, genera le osservazioni attraverso il modulo sensoriale, che restituisce sempre la lettura dell'olfatto e, se attivato nel passo precedente, anche quella del radar. Il radar funziona in modalità one-shot: dopo una lettura si disattiva e deve essere nuovamente attivato.

**L'agente** riceve le osservazioni e svolge due compiti. Il primo è l'aggiornamento della propria credenza q(s) sulla posizione della mela, ed è in questa fase che i due metodi si differenziano, poiché il primo ricorre all'aggiornamento bayesiano esplicito e il secondo alla PosteriorNet. Il secondo compito è la scelta dell'azione, effettuata valutando l'Expected Free Energy di ciascuna delle cinque azioni possibili, ossia le quattro mosse e il radar; questa fase è identica per entrambi i metodi.

**L'attuatore** riceve l'azione selezionata e la applica al mondo, dopo averne verificato la compatibilità con i vincoli fisici. Se l'agente sceglie il radar senza disporre di energia sufficiente, il serpente prosegue in linea retta senza effettuare la scansione; se invece la mossa scelta lo porterebbe contro un muro, un ostacolo o il proprio corpo, viene eseguita la mossa successiva nell'ordine di preferenza dell'agente. Come nella tesi di riferimento, i vincoli vengono applicati dopo la decisione: in questo modo il criterio decisionale rimane lo stesso per entrambi i metodi e i limiti fisici restano una proprietà del mondo.

A ogni passo del gioco il ciclo di interazione si svolge nei seguenti punti:

1. Il mondo produce un'osservazione o<sub>t</sub> tramite il modulo sensoriale;
2. L'agente aggiorna la propria credenza q(s<sub>t</sub>) sulla base di o<sub>t</sub> e della mossa precedente;
3. L'agente calcola l'EFE di ciascuna azione e sceglie quella di valore minimo;
4. L'attuatore applica i vincoli fisici ed esegue l'azione: il serpente si sposta oppure, nel caso del radar, prosegue in linea retta attivando la scansione, che rappresenta l'unica azione a consumare energia; se raggiunge la mela, la mangia e ricarica l'energia;
5. Il ciclo riprende dalla prima fase a partire dalla nuova posizione.

Quando il serpente mangia la mela o subisce un KO, la mela viene riposizionata e la credenza dell'agente torna alla distribuzione uniforme, che assegna il 25% di probabilità a ciascuna direzione. In caso di KO la partita ricomincia, ma l'agente viene mantenuto, così che la PosteriorNet conservi quanto appreso nelle partite precedenti.

Questa struttura consente di interpretare sia le grandezze legate all'inferenza, come la credenza, l'entropia e la VFE, sia le scelte dell'agente guidate dall'EFE. Nel sito, il pannello laterale mostra tali passaggi in tempo reale seguendo le fasi del ciclo: la sezione dedicata a ciò che il serpente percepisce corrisponde alla prima fase, quella relativa a ciò che crede alla seconda, mentre le sezioni che illustrano la decisione e le sue motivazioni corrispondono alla terza e alla quarta.

### 1.3 Variabili del problema: stato nascosto, osservazioni, azioni

Coerentemente con l'impostazione della tesi di riferimento, all'interno del ciclo descritto nella sezione [sezione 1.2](#12-architettura-del-sistema-e-ciclo-di-interazione) il problema viene formalizzato mediante variabili discrete, ossia variabili che assumono valori in un insieme finito. Rispetto al caso del drone, in cui lo stato latente e le azioni erano discreti mentre le osservazioni di vibrazione e temperatura erano grandezze continue, nel presente lavoro anche le osservazioni hanno natura discreta, poiché ciascun sensore restituisce una delle quattro direzioni possibili. Si distinguono pertanto tre insiemi di variabili: lo stato nascosto, che descrive la condizione del mondo; le osservazioni, che rappresentano l'informazione percepita dall'agente; le azioni, che costituiscono le sue possibilità di intervento sull'ambiente.

#### Stato nascosto

Lo stato nascosto al tempo t corrisponde alla **direzione in cui si trova la mela rispetto alla testa del serpente**:

$$s_t \in \{\text{su},\ \text{giù},\ \text{sinistra},\ \text{destra}\}$$

Lo stato viene determinato confrontando la posizione della mela con quella della testa e individuando l'asse lungo il quale la distanza è maggiore: se lo scostamento orizzontale è maggiore o uguale a quello verticale, lo stato assume il valore "sinistra" o "destra", altrimenti "su" o "giù". Lo stato rappresenta quindi la direzione prevalente in cui si trova la mela, e non il percorso più breve per raggiungerla.

Lo stato è detto nascosto perché il serpente non vede la mela, che sullo schermo è visibile soltanto all'osservatore. L'agente può farsene un'idea esclusivamente attraverso le osservazioni, e il suo compito a ogni passo consiste proprio nello stimare tale stato.

#### Osservazioni

A ogni passo l'agente riceve un'osservazione o<sub>t</sub> che può provenire da due canali sensoriali. Il primo è l'olfatto, sempre disponibile, che indica una delle quattro direzioni ed è corretto nel 55% dei casi; nel restante 45% segnala una delle altre tre direzioni, ciascuna con probabilità pari al 15%. Si tratta quindi di un indizio debole, analogo alla vibrazione del drone, che da solo non consente di distinguere con sicurezza gli stati. Il secondo canale è il radar, disponibile soltanto nel passo successivo alla sua attivazione, che indica anch'esso una delle quattro direzioni ma risulta corretto nel 95% dei casi, con un errore di circa l'1,7% per ciascuna delle altre tre. Il radar svolge il ruolo che nella tesi di riferimento era affidato alla temperatura: fornisce un'informazione molto accurata, ma deve essere richiesto esplicitamente mediante un'azione dedicata e, dopo una lettura, si disattiva.

La disponibilità della lettura del radar è rappresentata da una maschera mt ∈ {0, 1}, che assume valore 1 esclusivamente nel passo in cui la lettura è presente, ossia nel passo successivo all'attivazione del radar. Nell'interfaccia del gioco l'attivazione del radar è resa visibile da un cerchio giallo attorno alla testa del serpente, che segnala all'osservatore il momento in cui l'agente sceglie di raccogliere informazione; la lettura corrispondente viene acquisita al passo seguente. L'osservazione assume quindi due forme:

- In assenza della lettura del radar (m<sub>t</sub> = 0): o<sub>t</sub> = [olfatto<sub>t</sub>]
- In presenza della lettura del radar (m<sub>t</sub> = 1): o<sub>t</sub> = [olfatto<sub>t</sub>, radar<sub>t</sub>]

#### Azioni

L'agente può scegliere tra cinque azioni discrete:

$$a_t \in \{\text{su},\ \text{giù},\ \text{sinistra},\ \text{destra},\ \text{radar}\}$$

Le quattro mosse costituiscono le azioni pragmatiche: spostano la testa del serpente di una cella e modificano la posizione relativa della mela, avvicinando l'agente al proprio obiettivo. Il radar costituisce invece l'azione epistemica, il cui scopo non è avvicinarsi alla mela ma acquisire informazione. Quando viene selezionato, il serpente prosegue nella direzione in cui si stava muovendo e attiva il radar, la cui lettura sarà disponibile al passo successivo; è inoltre l'unica azione che comporta un consumo di energia.

Come nel caso del drone, a ogni passo il serpente deve quindi stabilire se muoversi sulla base delle informazioni di cui dispone oppure investire parte della propria energia per acquisirne di nuove. Le mosse sono infine soggette a un vincolo fisico, analogo a quello del gioco Snake tradizionale: il serpente non può invertire la propria direzione di marcia ripiegando su sé stesso.


### 1.4 Le regole del gioco: ostacoli, energia, crescita

Le regole del gioco stabiliscono il comportamento del mondo, cioè del processo che genera gli stati e le osservazioni con cui l'agente si confronta. Esse riprendono in larga parte quelle del gioco Snake tradizionale, alle quali sono state aggiunte alcune modifiche pensate per avvicinare il problema al caso di studio del drone.

La partita si svolge su una griglia di 15 × 15 celle, delimitata da muri che il serpente non può attraversare. All'inizio il serpente occupa tre celle al centro della griglia ed è rivolto verso destra. La mela viene collocata in una cella libera scelta a caso, a una distanza di almeno quattro celle dalla testa, in modo che non possa essere raggiunta senza una vera attività di ricerca. Ogni volta che il serpente la mangia il punteggio cresce di un punto e la mela viene riposizionata con lo stesso criterio, mentre la lunghezza del serpente aumenta di una cella ogni cinque mele.

La difficoltà cresce nel corso della partita grazie agli ostacoli presenti sulla griglia. All'inizio ne compaiono tre, e a ogni mela mangiata se ne aggiungono altri due, fino a un massimo di quaranta. Anche la loro disposizione cambia ogni volta che la mela viene raccolta, così che il serpente non possa contare su una configurazione già vista.

Al posto della batteria del drone, il serpente dispone di una riserva di energia che parte da 20 unità. Ogni attivazione del radar ne consuma una, mentre ogni mela mangiata ne restituisce cinque. Gli spostamenti, al contrario, sono gratuiti, per cui l'energia pone un limite soltanto all'uso dell'azione epistemica: quando la riserva si esaurisce il radar non può più essere attivato e il serpente prosegue nella propria direzione senza effettuare la scansione.

Il serpente perde la partita quando la sua testa urta un muro, un ostacolo o una parte del proprio corpo. Dopo un breve intervallo inizia una nuova partita, nella quale punteggio, energia e ostacoli tornano ai valori iniziali; l'agente invece non viene sostituito, e la PosteriorNet può quindi continuare ad apprendere da una partita all'altra.

Va sottolineato che tutte queste regole appartengono al mondo e non all'agente. Il modello generativo del serpente descrive soltanto la direzione della mela e il modo in cui questa cambia a seguito delle mosse, senza alcuna rappresentazione di ostacoli, muri o lunghezza del corpo. Questi elementi entrano in gioco solamente attraverso i vincoli fisici che l'attuatore applica dopo la decisione, come visto nella [sezione 1.2](#12-architettura-del-sistema-e-ciclo-di-interazione). Di conseguenza il confronto tra i due metodi riguarda unicamente il modo in cui l'agente stima la posizione della mela, mentre le difficoltà poste dall'ambiente sono identiche per entrambi.

I parametri del gioco sono riassunti nella [Tabella 1.2](#tabella-12).

<a id="tabella-12"></a>

| Parametro | Valore |
|---|---|
| Dimensione della griglia | 15 × 15 celle |
| Lunghezza iniziale del serpente | 3 celle |
| Bordi | muri non attraversabili |
| Distanza minima della mela dalla testa | 4 celle |
| Crescita del serpente | +1 cella ogni 5 mele |
| Ostacoli iniziali | 3 |
| Ostacoli aggiunti per ogni mela | 2 |
| Numero massimo di ostacoli | 40 |
| Energia iniziale | 20 |
| Costo del radar | 1 unità di energia |
| Energia recuperata per ogni mela | 5 |

*Tabella 1.2 – Parametri del gioco*


### 1.5 Metodi a confronto (overview) 

Questa sezione presenta in modo sintetico i due metodi implementati, la cui formalizzazione e i cui dettagli implementativi sono rimandati ai capitoli successivi. Entrambi seguono il ciclo descritto nella [sezione 1.2](#12-architettura-del-sistema-e-ciclo-di-interazione) e scelgono l'azione minimizzando l'Expected Free Energy; ciò che li distingue è soltanto il modo in cui l'agente ricava, a ogni passo, la propria credenza sulla direzione della mela. Mantenendo invariati il gioco, le osservazioni, le azioni e il criterio decisionale, è possibile osservare l'effetto del solo metodo di inferenza.


#### 1.5.1 Metodo Inferenza esplicita + EFE

Nel primo metodo l'agente conserva una distribuzione di credenza $q(s_t)$ sui quattro stati possibili e la aggiorna a ogni passo applicando il teorema di Bayes. L'aggiornamento mette insieme due informazioni: la previsione della posizione della mela dopo l'ultima mossa, ottenuta tramite le matrici di transizione, e il grado di compatibilità dell'osservazione ricevuta con ciascuno stato, espresso dalle matrici di likelihood dell'olfatto e del radar. Entrambe sono stabilite a priori dal progettista e costituiscono il modello generativo dell'agente.

Si tratta quindi della variante completamente basata sul modello, nella quale tanto l'inferenza quanto la decisione dipendono da quantità esplicite e verificabili. Il metodo funziona correttamente fin dal primo passo e il suo comportamento si presta a essere interpretato con facilità; la qualità delle stime, d'altra parte, dipende interamente dall'accuratezza del modello definito a mano.


#### 1.5.2 Metodo Inferenza ammortizzata con PosteriorNet + EFE

Il secondo metodo conserva lo stesso criterio decisionale basato sull'EFE, ma affida la stima della credenza a una rete neurale, la PosteriorNet, che calcola direttamente $q_\theta(s_t \mid o_t, a_{t-1})$. La rete riceve in ingresso l'osservazione corrente e la mossa precedente e restituisce, con un'unica forward-pass, una distribuzione sui quattro stati.

L'addestramento avviene in modo supervisionato durante il gioco stesso. La direzione reale della mela, conosciuta dal mondo, viene impiegata soltanto come etichetta per l'apprendimento e non è mai disponibile all'agente nel momento in cui decide. L'approccio risulta più rapido in fase di esecuzione e non richiede di descrivere manualmente il legame tra osservazioni e stati; in compenso, nelle prime fasi la rete non ha ancora imparato a fornire stime affidabili e il comportamento del serpente appare incerto.


#### Sintesi del confronto

Gli elementi che i due metodi condividono e quelli che li differenziano sono riassunti nella [Tabella 1.3](#tabella-13).

<a id="tabella-13"></a>

| | Metodo Inferenza esplicita | Metodo Inferenza ammortizzata |
|---|---|---|
| Calcolo della credenza | aggiornamento bayesiano con matrici A e B | forward-pass di una rete neurale |
| Conoscenze richieste a priori | modello completo di osservazioni e transizioni | struttura della rete e dati di addestramento |
| Fase di apprendimento | assente | presente, online durante il gioco |
| Interpretabilità | elevata | ridotta |
| Selezione dell'azione | EFE  | EFE  |
| Osservazioni, azioni e vincoli | comuni | comuni |

*Tabella 1.3 – Confronto sintetico tra i due metodi*


### 1.6 Domande di ricerca e ipotesi

Il confronto tra i due metodi si basa su alcune domande di ricerca, relative al modo in cui l'agente affronta l'incertezza, alle situazioni in cui decide di raccogliere informazione e all'equilibrio tra prestazioni e costo dell'inferenza ammortizzata. Nello specifico, il lavoro intende rispondere alle seguenti domande:

1. In che misura i due metodi differiscono nella gestione dell'incertezza sulla posizione della mela, sia nelle prime fasi del gioco sia quando il comportamento dell'agente si è stabilizzato?
2. La scelta dell'azione basata sull'EFE porta il serpente a ricorrere al radar in modo mirato, cioè soprattutto nelle situazioni in cui la sua credenza è incerta?
3. La PosteriorNet è in grado di raggiungere prestazioni paragonabili a quelle dell'inferenza esplicita, riducendo nel contempo il costo computazionale di ciascun passo, e quale peso ha la fase iniziale di apprendimento?

A partire da queste domande vengono formulate tre ipotesi. Per quanto riguarda la prima, ci si attende che il Metodo Inferenza esplicita + EFE fornisca fin dall'inizio una credenza coerente con le osservazioni, mentre il Metodo Inferenza ammortizzata con PosteriorNet + EFE dovrebbe partire da una credenza poco informativa, caratterizzata da un'entropia elevata, destinata a diventare via via più precisa man mano che l'addestramento procede. Riguardo alla seconda, si suppone che la combinazione tra valore epistemico e valore pragmatico spinga l'EFE a favorire il radar quando le indicazioni dell'olfatto lasciano il serpente nell'incertezza, e a preferire invece gli spostamenti quando la credenza è già concentrata su una direzione. Per la terza, infine, si ipotizza che, una volta superata la fase di apprendimento, la PosteriorNet ottenga prestazioni vicine a quelle del Metodo Inferenza esplicita + EFE entro un margine misurabile, con un costo per passo inferiore, dato che l'aggiornamento esplicito viene sostituito da una sola forward-pass.


### 1.7	Metriche

Per poter rispondere alle domande di ricerca presentate nella [sezione 1.6](#16-domande-di-ricerca-e-ipotesi), nel corso di ogni esecuzione vengono registrate, passo dopo passo, diverse grandezze che descrivono tanto lo stato interno dell'agente quanto il suo comportamento all'interno del gioco. Per comodità di esposizione, queste grandezze possono essere suddivise in cinque gruppi.

Il primo gruppo riguarda la credenza dell'agente. A ogni passo vengono salvate le probabilità q(s<sub>t</sub>) attribuite alle quattro direzioni, insieme all'entropia H(q), che indica quanto la credenza sia distribuita tra più stati e rappresenta quindi una misura diretta dell'incertezza del serpente. Accanto a queste viene calcolata l'accuratezza della credenza, intesa come la percentuale di passi in cui la direzione ritenuta più probabile corrisponde alla posizione effettiva della mela. Questa grandezza può essere ottenuta soltanto a posteriori, dal momento che la posizione reale della mela non è mai nota all'agente durante la partita.

Un secondo insieme di grandezze deriva dalla free energy. Oltre alla Variational Free Energy (VFE) vengono registrate le sue due componenti, accuracy e complexity, che aiutano a capire da un lato quanto l'agente riesca a spiegare le osservazioni ricevute e dall'altro quanto debba rivedere la propria credenza rispetto alle previsioni. Per il Metodo Inferenza ammortizzata tali valori hanno una funzione puramente diagnostica: vengono calcolati a partire dal modello generativo fissato, che la rete non utilizza, così da poter essere confrontati con quelli del Metodo Inferenza esplicita.

Le scelte dell'agente sono descritte da un terzo gruppo di metriche, che comprende per ogni passo l'azione selezionata, il valore di EFE e la probabilità associati a ciascuna delle cinque azioni possibili e gli eventuali interventi dei vincoli fisici, ossia i casi in cui l'attuatore sostituisce l'azione scelta perché non eseguibile. Un'attenzione particolare viene dedicata al radar: osservare quanto spesso viene utilizzato, e in quali condizioni di incertezza, permette di stabilire se l'agente ricorra all'azione epistemica in modo mirato

Il quarto gruppo misura l'andamento del gioco vero e proprio, attraverso il numero di mele mangiate, il numero medio di passi necessari per raggiungerne una, il numero di KO, il punteggio massimo ottenuto in una singola partita e l'evoluzione dell'energia nel tempo.

L'ultimo gruppo, infine, è legato soprattutto al confronto con la PosteriorNet. Per entrambi i metodi viene misurato il tempo richiesto dall'inferenza a ciascun passo, mentre per il Metodo Inferenza ammortizzata si registra anche la loss di cross-entropy, utile per seguire l'andamento dell'addestramento della rete.

Tutte le grandezze vengono calcolate direttamente nel browser, nella stessa versione JavaScript del gioco pubblicata nel sito, e memorizzate in un registro con una riga per ogni passo. Il registro può essere scaricato in formato CSV tramite un apposito comando dell'interfaccia e raccoglie i dati di entrambi i metodi, distinti da una colonna che indica a quale agente si riferisce ciascuna riga. Gli stessi dati sono riassunti anche nella sezione dei risultati del sito. Qui una serie di grafici mette a confronto i due agenti, mostrando nel tempo le mele mangiate, l'accuratezza della credenza, l'entropia, la VFE, l'uso del radar e la probabilità di attivarlo, mentre una tabella riporta i valori medi di ciascuna metrica. Per raccogliere in poco tempo un numero adeguato di passi, l'interfaccia consente infine di eseguire la simulazione in modalità accelerata, senza attendere l'intervallo tra un passo e l'altro.

Il legame tra ciascun gruppo di metriche e le domande di ricerca è riassunto nella [Tabella 1.4](#tabella-14).

<a id="tabella-14"></a>

| Gruppo | Metriche | Domanda di ricerca |
|---|---|---|
| Credenza | probabilità q(s), entropia H(q), accuratezza della credenza | 1 |
| Free energy | VFE, accuracy, complexity | 1 |
| Decisione | azione scelta, EFE e probabilità delle azioni, uso del radar, interventi dei vincoli | 2 |
| Andamento del gioco | mele mangiate, passi per mela, KO, punteggio massimo, energia | 3 |
| Costo e apprendimento | tempo di inferenza per passo, loss della PosteriorNet | 3 |

*Tabella 1.4 – Metriche registrate e domande di ricerca associate*


## Capitolo 2: Formalizzazione: modello generativo, VFE ed EFE 

### 2.1 Notazione

Prima di descrivere il modello generativo è opportuno fissare la notazione che verrà utilizzata nel corso del capitolo. Le variabili sono le stesse già introdotte in termini descrittivi nella [sezione 1.3](#13-variabili-del-problema-stato-nascosto-osservazioni-azioni); in questa sede vengono definite in modo formale, così da poterle impiegare nella costruzione del modello e nel calcolo della VFE e dell'EFE.

Il gioco viene trattato come un processo a tempo discreto, nel quale ogni passo coincide con un movimento del serpente e viene indicato con $t = 1, \dots, T$. A ciascun passo sono associate tre variabili. La prima è lo stato nascosto $s_t$, che rappresenta la direzione della mela rispetto alla testa del serpente e assume valori nell'insieme $S = \{\text{su},\ \text{giù},\ \text{sinistra},\ \text{destra}\}$; come già osservato, l'agente non ha modo di conoscerlo direttamente. La seconda è l'osservazione $o_t$, formata dalla lettura dell'olfatto $o^{\text{olf}}_t \in S$, sempre disponibile, e da quella del radar $o^{\text{rad}}_t \in S$, presente solo quando la maschera $m_t \in \{0, 1\}$ vale 1. La terza è l'azione $a_t$, scelta dall'agente nell'insieme $A = \{\text{su},\ \text{giù},\ \text{sinistra},\ \text{destra},\ \text{radar}\}$ e applicata al mondo per mezzo dell'attuatore.

Non potendo osservare lo stato, l'agente ne conserva una stima sotto forma di distribuzione di probabilità sui quattro valori possibili. Questa distribuzione, indicata con $q(s_t)$, prende il nome di credenza e approssima il posterior $p(s_t \mid o_{1:t}, a_{1:t-1})$. Si tratta della grandezza su cui si fonda l'intero funzionamento dell'agente: è oggetto dell'inferenza, che la aggiorna minimizzando la Variational Free Energy, ed è il punto di partenza della decisione, che si basa sul calcolo dell'Expected Free Energy. All'inizio di ogni ricerca, cioè quando parte una nuova partita o quando la mela viene riposizionata, l'agente non ha alcuna indicazione sulla posizione dell'obiettivo, e la credenza coincide con il prior iniziale $D$, che distribuisce la probabilità in parti uguali tra le quattro direzioni:

$$q(s) = D = \left(\tfrac{1}{4},\ \tfrac{1}{4},\ \tfrac{1}{4},\ \tfrac{1}{4}\right)$$

Come di consueto, si assume poi che il processo abbia una struttura markoviana. In altre parole, lo stato al passo successivo dipende unicamente dallo stato attuale e dall'azione eseguita, e l'osservazione dipende unicamente dallo stato in cui viene prodotta:

$$p(s_{t+1} \mid s_{1:t}, a_{1:t}) = p(s_{t+1} \mid s_t, a_t) \qquad\qquad p(o_t \mid s_{1:t}) = p(o_t \mid s_t)$$

Grazie a questa ipotesi il modello generativo può essere scomposto in componenti semplici, presentate nella sezione 2.2, e le quantità di interesse possono essere calcolate passo per passo, senza dover tenere conto dell'intera storia del gioco.

Resta da chiarire il trattamento del radar. Quando l'agente sceglie questa azione il serpente continua a muoversi nella direzione che stava già seguendo, e dal punto di vista della dinamica ciò che conta è proprio questo spostamento. Per tale ragione, nelle matrici di transizione l'azione radar viene ricondotta alla mossa corrispondente alla direzione attuale del serpente.

I simboli introdotti sono riassunti nella [Tabella 2.1](#tabella-21).

<a id="tabella-21"></a>

| Simbolo | Significato |
|---|---|
| $t$ | passo del gioco |
| $s_t$ | stato nascosto: direzione della mela rispetto alla testa |
| $S$ | insieme dei quattro stati possibili |
| $o_t$ | osservazione al passo $t$ |
| $o^{\text{olf}}_t$, $o^{\text{rad}}_t$ | lettura dell'olfatto e del radar |
| $m_t$ | maschera del radar: 1 se la lettura è presente, 0 altrimenti |
| $a_t$ | azione scelta al passo $t$ |
| $A$ | insieme delle cinque azioni possibili |
| $q(s_t)$ | credenza dell'agente sullo stato |
| $D$ | prior iniziale, uniforme sui quattro stati |
| $p(o_t \mid s_t)$ | likelihood, descritta dalle matrici A (sezione 2.2.1) |
| $p(s_{t+1} \mid s_t, a_t)$ | modello di transizione, descritto dalle matrici B (sezione 2.2.2) |
| $p_C(o)$ | preferenze dell'agente sulle osservazioni (sezione 2.2.3) |

*Tabella 2.1 – Notazione utilizzata nel Capitolo 2*

