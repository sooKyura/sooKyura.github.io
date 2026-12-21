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

I parametri del gioco sono riassunti nella [Tabella 1.4](#tabella-14).

<a id="tabella-14"></a>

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

*Tabella 1.4 – Parametri del gioco*


### 1.5 Metodi a confronto (overview) 

Questa sezione presenta in modo sintetico i due metodi implementati, la cui formalizzazione e i cui dettagli implementativi sono rimandati ai capitoli successivi. Entrambi seguono il ciclo descritto nella [sezione 1.2](#12-architettura-del-sistema-e-ciclo-di-interazione) e scelgono l'azione minimizzando l'Expected Free Energy; ciò che li distingue è soltanto il modo in cui l'agente ricava, a ogni passo, la propria credenza sulla direzione della mela. Mantenendo invariati il gioco, le osservazioni, le azioni e il criterio decisionale, è possibile osservare l'effetto del solo metodo di inferenza.


#### 1.5.1 Metodo Inferenza esplicita + EFE

Nel primo metodo l'agente conserva una distribuzione di credenza $q(s_t)$ sui quattro stati possibili e la aggiorna a ogni passo applicando il teorema di Bayes. L'aggiornamento mette insieme due informazioni: la previsione della posizione della mela dopo l'ultima mossa, ottenuta tramite le matrici di transizione, e il grado di compatibilità dell'osservazione ricevuta con ciascuno stato, espresso dalle matrici di likelihood dell'olfatto e del radar. Entrambe sono stabilite a priori dal progettista e costituiscono il modello generativo dell'agente.

Si tratta quindi della variante completamente basata sul modello, nella quale tanto l'inferenza quanto la decisione dipendono da quantità esplicite e verificabili. Il metodo funziona correttamente fin dal primo passo e il suo comportamento si presta a essere interpretato con facilità; la qualità delle stime, d'altra parte, dipende interamente dall'accuratezza del modello definito a mano.


#### 1.5.2 Metodo Inferenza ammortizzata con PosteriorNet + EFE

Il secondo metodo conserva lo stesso criterio decisionale basato sull'EFE, ma affida la stima della credenza a una rete neurale, la PosteriorNet, che calcola direttamente $q_\theta(s_t \mid o_t, a_{t-1})$. La rete riceve in ingresso l'osservazione corrente e la mossa precedente e restituisce, con un'unica forward-pass, una distribuzione sui quattro stati.

L'addestramento avviene in modo supervisionato durante il gioco stesso. La direzione reale della mela, conosciuta dal mondo, viene impiegata soltanto come etichetta per l'apprendimento e non è mai disponibile all'agente nel momento in cui decide. L'approccio risulta più rapido in fase di esecuzione e non richiede di descrivere manualmente il legame tra osservazioni e stati; in compenso, nelle prime fasi la rete non ha ancora imparato a fornire stime affidabili e il comportamento del serpente appare incerto.


#### Sintesi del confronto

Gli elementi che i due metodi condividono e quelli che li differenziano sono riassunti nella [Tabella 1.5](#tabella-15).

<a id="tabella-15"></a>

| | Metodo Inferenza esplicita | Metodo Inferenza ammortizzata |
|---|---|---|
| Calcolo della credenza | aggiornamento bayesiano con matrici A e B | forward-pass di una rete neurale |
| Conoscenze richieste a priori | modello completo di osservazioni e transizioni | struttura della rete e dati di addestramento |
| Fase di apprendimento | assente | presente, online durante il gioco |
| Interpretabilità | elevata | ridotta |
| Selezione dell'azione | EFE  | EFE  |
| Osservazioni, azioni e vincoli | comuni | comuni |

*Tabella 1.5 – Confronto sintetico tra i due metodi*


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

Il legame tra ciascun gruppo di metriche e le domande di ricerca è riassunto nella [Tabella 1.7](#tabella-17).

<a id="tabella-17"></a>

| Gruppo | Metriche | Domanda di ricerca |
|---|---|---|
| Credenza | probabilità q(s), entropia H(q), accuratezza della credenza | 1 |
| Free energy | VFE, accuracy, complexity | 1 |
| Decisione | azione scelta, EFE e probabilità delle azioni, uso del radar, interventi dei vincoli | 2 |
| Andamento del gioco | mele mangiate, passi per mela, KO, punteggio massimo, energia | 3 |
| Costo e apprendimento | tempo di inferenza per passo, loss della PosteriorNet | 3 |

*Tabella 1.7 – Metriche registrate e domande di ricerca associate*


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


### 2.2 Modello generativo del serpente

Il modello generativo rappresenta il modo in cui l'agente si figura il funzionamento del mondo: come evolve la posizione della mela e quali osservazioni ne derivano. Occorre tenerlo distinto dal processo generativo, cioè dal gioco vero e proprio. Il gioco conosce con esattezza la posizione della mela e segue regole deterministiche, mentre il modello generativo è soltanto l'ipotesi che l'agente formula su quel processo, espressa in termini di probabilità. Le due descrizioni non sono necessariamente coincidenti, e la bontà delle decisioni dipende anche da quanto la seconda riesce ad avvicinarsi alla prima.

L'ipotesi markoviana introdotta nella [sezione 2.1](#21-notazione) consente di scomporre il modello in tre parti. La prima è la likelihood $p(o_t \mid s_t)$, che mette in relazione le osservazioni con gli stati; la seconda è il modello di transizione $p(s_{t+1} \mid s_t, a_t)$, che descrive come cambia la direzione della mela dopo una mossa; la terza è costituita dalle preferenze $p_C(o)$, che non dicono nulla sul funzionamento del mondo ma esprimono quali osservazioni l'agente desidera ricevere. Trattandosi di variabili discrete, ognuna di queste componenti si presta a essere rappresentata sotto forma di tabella.

#### 2.2.1 Likelihood: le matrici A di olfatto e radar

Nella tesi di riferimento le osservazioni erano grandezze continue e la likelihood veniva descritta mediante distribuzioni gaussiane. Nel gioco, al contrario, ciascun sensore restituisce una delle quattro direzioni, e il legame tra osservazioni e stati può essere espresso con una matrice $A$, nella quale l'elemento $A[o][s]$ indica la probabilità di osservare la direzione $o$ quando la mela si trova nella direzione $s$.

I due sensori condividono la stessa struttura. La direzione corretta viene segnalata con una probabilità fissata, mentre la probabilità residua di errore si distribuisce in parti uguali sulle altre tre direzioni. Nel caso dell'olfatto la direzione corretta viene indicata con probabilità 0,55, da cui si ottiene la matrice seguente.

<a id="tabella-221"></a>

| $o$ \ $s$ | su | giù | sinistra | destra |
|---|---|---|---|---|
| **su** | 0,55 | 0,15 | 0,15 | 0,15 |
| **giù** | 0,15 | 0,55 | 0,15 | 0,15 |
| **sinistra** | 0,15 | 0,15 | 0,55 | 0,15 |
| **destra** | 0,15 | 0,15 | 0,15 | 0,55 |

*Tabella 2.2.1 – Matrice di likelihood dell'olfatto A<sub>olf</sub>*

La matrice del radar, $A_{\text{rad}}$, ha la medesima forma, ma con 0,95 sulla diagonale e circa 0,017 negli altri elementi. Il confronto tra le due mostra con chiarezza il diverso peso dei sensori: una lettura dell'olfatto modifica la credenza solo in misura limitata, mentre una lettura del radar è sufficiente a concentrarla quasi del tutto su una direzione.

Dato lo stato, le letture dei due sensori vengono considerate indipendenti, per cui la likelihood complessiva è il prodotto dei due contributi. La maschera $m_t$ fa sì che il radar intervenga soltanto quando la sua lettura è disponibile:

$$p(o_t \mid s_t) = A_{\text{olf}}[o^{\text{olf}}_t][s_t] \cdot A_{\text{rad}}[o^{\text{rad}}_t][s_t]^{\ m_t}$$

Se $m_t = 0$, il fattore relativo al radar vale 1 e non incide sul risultato. Nel codice la likelihood viene calcolata come somma dei logaritmi dei due termini e limitata inferiormente da un valore molto piccolo, accorgimento che evita gli errori numerici legati a probabilità troppo vicine a zero.

#### 2.2.2 Transizioni: le matrici B delle mosse

Il modello di transizione descrive in che modo la direzione della mela cambia dopo una mossa del serpente. A ciascuna delle quattro mosse è associata una matrice $B_a$, il cui elemento $B_a[i][j]$ esprime la probabilità che la mela si trovi nella direzione $i$ al passo successivo, sapendo che si trovava nella direzione $j$ e che il serpente ha compiuto la mossa $a$. Ogni colonna della matrice somma a 1.

I valori sono stati ricavati da semplici considerazioni geometriche, distinguendo tre casi a seconda della relazione tra la mossa e la posizione della mela. Quando il serpente si dirige verso la mela, questa rimane con buona probabilità nella stessa direzione (0,85), ma può spostarsi di lato nel momento in cui il serpente si allinea con essa, con probabilità 0,075 per ciascun lato. Quando invece il serpente si muove nel verso opposto, la mela resta con certezza alle sue spalle. Infine, se la mela si trova di lato, continua a trovarsi di lato con probabilità 0,80, mentre nel restante 0,20 dei casi finisce dietro al serpente, perché lo spostamento fa crescere la distanza lungo l'asse del movimento.

La [Tabella 2.2.2](#tabella-222) riporta, a titolo di esempio, la matrice relativa alla mossa verso destra.

<a id="tabella-222"></a>

| $s_{t+1}$ \ $s_t$ | su | giù | sinistra | destra |
|---|---|---|---|---|
| **su** | 0,80 | 0 | 0 | 0,075 |
| **giù** | 0 | 0,80 | 0 | 0,075 |
| **sinistra** | 0,20 | 0,20 | 1,00 | 0 |
| **destra** | 0 | 0 | 0 | 0,85 |

*Tabella 2.2.2 – Matrice di transizione B<sub>destra</sub>*

Il radar non dispone di una propria matrice di transizione. Quando viene attivato il serpente continua a muoversi nella direzione che stava già seguendo, e per questo motivo, ai fini della dinamica, l'azione radar viene trattata come la mossa corrispondente alla direzione attuale.

A partire dalla credenza del passo precedente, le matrici di transizione permettono di calcolare il prior predittivo, cioè la previsione della posizione della mela formulata prima di ricevere la nuova osservazione:

$$q(s_t \mid a_{t-1}) = \sum_{s_{t-1}} B_{a_{t-1}}[s_t][s_{t-1}] \ q(s_{t-1})$$

Queste matrici costituiscono comunque un'approssimazione. Nel gioco la direzione della mela cambia in modo deterministico, in funzione della distanza effettiva tra la testa e la mela; l'agente, però, questa distanza non la conosce, e le probabilità contenute nelle matrici esprimono proprio la sua incertezza al riguardo.

#### 2.2.3 Preferenze: sentire la mela davanti

L'ultima componente del modello rappresenta l'obiettivo dell'agente. In linea con l'impostazione dell'Active Inference, tale obiettivo non viene formulato attraverso una ricompensa, ma come una distribuzione di preferenza $p_C(o)$ sulle osservazioni: il serpente desidera percepire la mela davanti a sé, ovvero nella direzione verso cui si sta muovendo.

Le preferenze sono definite in relazione alla mossa eseguita. Per ogni direzione osservata si valuta se la mela verrebbe a trovarsi davanti, di lato o dietro al serpente, e a ciascuna situazione si associa un valore: 0 per la posizione frontale, −1,5 per ciascuno dei due lati e −3 per quella posteriore. Questi valori vengono successivamente normalizzati in modo da ottenere una distribuzione di probabilità a tutti gli effetti, il cui logaritmo è riportato nella [Tabella 2.2.3](#tabella-223).

<a id="tabella-223"></a>

| Posizione della mela rispetto alla mossa | $\log p_C(o)$ | $p_C(o)$ |
|---|---|---|
| davanti | −0,40 | 0,67 |
| di lato (ciascuno) | −1,90 | 0,15 |
| dietro | −3,40 | 0,03 |

*Tabella 2.2.3 – Preferenze dell'agente sulle osservazioni*

La decisione, tuttavia, non si basa su osservazioni già ricevute ma sugli stati che l'agente prevede di raggiungere. Per questo motivo a ciascuno stato si associa il valore atteso della log-preferenza, calcolato sulle osservazioni che quello stato produrrebbe attraverso l'olfatto:

$$\text{score}(s) = \sum_{o} A_{\text{olf}}[o][s] \ \log p_C(o)$$

Il punteggio risulta più alto per gli stati in cui la mela si trova davanti al serpente e costituisce la base del valore pragmatico dell'EFE, illustrato nella sezione 2.4.


### 2.3 Variational Free Energy (VFE)

Nell'Active Inference il processo di inferenza viene descritto attraverso la Variational Free Energy. Questa grandezza esprime quanto bene la credenza $q(s_t)$ riesca a rendere conto dell'osservazione appena ricevuta, ma tiene conto anche di quanto la credenza si sia dovuta allontanare da ciò che l'agente si aspettava prima di osservare. Nel gioco la VFE viene calcolata a ogni passo combinando tre elementi già incontrati: la credenza aggiornata $q(s_t)$, il prior predittivo $q(s_t \mid a_{t-1})$ descritto nella [sezione 2.2.2](#222-transizioni-le-matrici-b-delle-mosse) e la likelihood $p(o_t \mid s_t)$ della [sezione 2.2.1](#221-likelihood-le-matrici-a-di-olfatto-e-radar). La sua forma operativa è la seguente:

$$F_t = D_{KL}\big[q(s_t) \ \Vert\  q(s_t \mid a_{t-1})\big] - \mathbb{E}_{q}\big[\ln p(o_t \mid s_t)\big]$$

Con soli quattro stati possibili, il posterior esatto si ottiene senza alcuna difficoltà applicando il teorema di Bayes, che è esattamente quanto fa il Metodo Inferenza esplicita. In questo caso la credenza coincide con il posterior vero, la distanza tra le due si annulla e la VFE si riduce alla sorpresa dell'osservazione, $-\ln p(o_t)$. Diverso è il caso del Metodo Inferenza ammortizzata, nel quale la credenza è fornita dalla rete neurale e può non coincidere con il posterior esatto: la VFE incorpora allora anche questa differenza e, a parità di osservazioni, non può risultare inferiore a quella del Metodo Inferenza esplicita. In entrambi i casi la VFE viene registrata come indicatore diagnostico, che per il primo metodo descrive quanto le osservazioni siano sorprendenti per il modello e per il secondo segnala, in aggiunta, quanto la stima della rete si discosti da quella ottimale.

#### 2.3.1 Accuracy e complexity

Per interpretare i risultati sperimentali è utile scomporre la VFE in due termini:

$$F_t = \underbrace{D_{KL}\big[q(s_t) \ \Vert\  q(s_t \mid a_{t-1})\big]}_{\text{complexity}} \ -\  \underbrace{\mathbb{E}_{q}\big[\ln p(o_t \mid s_t)\big]}_{\text{accuracy}}$$

Il primo termine, la complexity, indica quanto la credenza aggiornata si sia allontanata dal prior predittivo, e quindi quanto l'agente abbia dovuto rivedere la previsione formulata dopo l'ultima mossa. Nel gioco aumenta soprattutto quando un'osservazione contraddice ciò che l'agente si aspettava, come succede quando il radar segnala una direzione diversa da quella ritenuta più probabile.

Il secondo termine, l'accuracy, esprime invece quanto l'osservazione risulti plausibile alla luce degli stati in cui l'agente crede. Assume valori elevati quando i sensori confermano la credenza e si riduce quando le loro indicazioni sono difficilmente conciliabili con essa. Dal momento che entra nella VFE con il segno negativo, un'accuracy più alta corrisponde a una free energy più bassa.

Esaminare i due termini separatamente consente di distinguere situazioni che la sola VFE confonderebbe. Se la credenza cambia perché i dati lo giustificano, la complexity cresce mentre l'accuracy resta buona; se invece l'osservazione è poco compatibile con il modello, è l'accuracy a diminuire, trascinando verso l'alto la VFE.

#### 2.3.2 Entropia della credenza

Oltre alla VFE, l'incertezza dell'agente può essere misurata in modo diretto tramite l'entropia della credenza:

$$H\big[q(s_t)\big] = -\sum_{s} q(s_t) \ln q(s_t)$$

L'entropia è massima, e vale $\ln 4 \approx 1{,}39$, quando la credenza è distribuita in modo uniforme sulle quattro direzioni, come avviene all'inizio di ogni ricerca; tende invece a zero quando la credenza si concentra su una sola direzione. Nel gioco si rivela una misura particolarmente eloquente, perché mostra con chiarezza la differenza tra i due sensori: con il solo olfatto la credenza rimane piuttosto diffusa, mentre dopo una lettura del radar l'entropia cala bruscamente.

Pur essendo entrambe legate all'incertezza, entropia e complexity misurano aspetti diversi. La complexity confronta la credenza con il prior predittivo e descrive quindi un cambiamento; l'entropia si limita a misurare quanto la credenza sia dispersa in un certo istante. È osservando queste grandezze insieme alla VFE che si ottiene un quadro completo del comportamento inferenziale dell'agente.

#### Un esempio numerico

Per rendere concrete queste definizioni si può considerare il primo passo successivo al riposizionamento della mela. La credenza parte dal prior uniforme, l'olfatto segnala la direzione "destra" e il radar non è attivo. Applicando il teorema di Bayes si ottiene una credenza che assegna 0,55 alla direzione "destra" e 0,15 a ciascuna delle altre tre, da cui derivano i valori riportati nella [Tabella 2.3](#tabella-23).

<a id="tabella-23"></a>

| Grandezza | Valore |
|---|---|
| Complexity | 0,20 |
| Accuracy | −1,18 |
| VFE | 1,39 |
| Entropia della credenza | 1,18 |

*Tabella 2.3 – Grandezze inferenziali al primo passo di una ricerca*

Il valore della VFE è pari a $\ln 4$, cioè alla sorpresa di un'osservazione che, partendo da una credenza uniforme, aveva probabilità $1/4$ di verificarsi. L'entropia passa dal valore massimo di 1,39 a 1,18: l'olfatto ha offerto un primo indizio, ma l'agente resta ancora piuttosto incerto, ed è proprio in situazioni come questa che diventa conveniente ricorrere al radar.


### 2.4 Expected Free Energy (EFE)

Se la VFE serve all'agente per interpretare ciò che ha già osservato, l'Expected Free Energy guarda in avanti ed è il criterio sulla base del quale l'agente decide che cosa fare. Per ciascuna azione possibile, l'agente immagina le conseguenze che essa produrrebbe e le giudica da due prospettive: l'informazione che gli consentirebbe di ottenere e la misura in cui lo avvicinerebbe alle osservazioni desiderate. A queste due prospettive corrispondono il valore epistemico e il valore pragmatico, dalla cui combinazione si ricava l'EFE di un'azione $a$:

$$G(a) = -\ \text{IG}(a) - \text{PG}(a)$$

Qui $\text{IG}(a)$ rappresenta il guadagno informativo atteso e $\text{PG}(a)$ il guadagno pragmatico. Dato che entrambi compaiono con il segno meno, l'azione preferibile è quella con l'EFE minima, cioè quella che riesce a conciliare nel modo migliore la raccolta di informazione e il raggiungimento dell'obiettivo. In linea con la tesi di riferimento, l'agente considera un orizzonte di un solo passo e confronta quindi le conseguenze immediate delle azioni, senza pianificare sequenze di mosse.

#### 2.4.1 Valore epistemico: l'information gain

Il valore epistemico indica in che misura un'azione possa ridurre l'incertezza dell'agente sulla posizione della mela. Per stimarlo si confronta la credenza che l'agente avrebbe dopo aver ricevuto l'osservazione prodotta dall'azione con quella che aveva prima di riceverla, misurandone la differenza con la divergenza di Kullback-Leibler e facendo la media su tutte le osservazioni possibili:

$$\text{IG}(a) = \mathbb{E}_{o \sim q(o \mid a)}\Big[D_{KL}\big[q(s \mid o, a) \ \Vert\  q(s \mid a)\big]\Big]$$

Il termine $q(s \mid a)$ è il prior predittivo, ossia la previsione sulla posizione della mela dopo l'azione, mentre $q(s \mid o, a)$ è la credenza che risulterebbe dall'osservazione $o$. Quanto più un'osservazione è in grado di modificare la credenza, tanto più cresce la divergenza, e con essa il valore epistemico dell'azione che permette di ottenerla.

Il valore atteso non viene calcolato in forma chiusa ma stimato con il metodo Monte Carlo. Nell'implementazione la procedura viene ripetuta 64 volte: a ogni ripetizione si estrae uno stato plausibile dal prior predittivo e, a partire da esso, un'osservazione generata secondo le matrici di likelihood, nella quale la lettura del radar compare solo se l'azione in esame è proprio il radar. Si calcola poi, con il teorema di Bayes, la credenza che l'agente avrebbe dopo quell'osservazione e la sua divergenza rispetto al prior predittivo. La media dei valori così ottenuti costituisce la stima dell'information gain. Affinché il confronto tra le azioni sia equo, tutte vengono valutate con la stessa sequenza di numeri casuali.

È questo meccanismo a conferire al radar il suo ruolo particolare. Con una semplice mossa l'agente riceve soltanto la lettura dell'olfatto, che modifica appena la credenza; attivando il radar ottiene invece un'osservazione molto più precisa. L'information gain del radar risulta perciò decisamente più alto di quello delle mosse, soprattutto quando la credenza è incerta e un'indicazione affidabile basterebbe a cambiarla in modo radicale.

#### 2.4.2 Valore pragmatico e costo del radar

Il valore pragmatico esprime quanto un'azione porti l'agente verso le osservazioni che preferisce. Si calcola pesando il punteggio $\text{score}(s)$, definito nella [sezione 2.2.3](#223-preferenze-sentire-la-mela-davanti), con la probabilità che dopo l'azione la mela si trovi in ciascuna direzione:

$$\text{PG}(a) = \sum_{s} q(s \mid a) \  \text{score}(s) \ -\  c(a)$$

Il punteggio è riferito alla mossa effettivamente compiuta, per cui un'azione ottiene un valore pragmatico elevato quando, una volta eseguita, l'agente si aspetta di avere la mela davanti a sé.

Il termine $c(a)$ è il costo che l'agente attribuisce all'azione nel momento della decisione. È nullo per le quattro mosse e vale 0,7 per il radar. Non va confuso con il consumo di energia descritto nella [sezione 1.4](#14-le-regole-del-gioco-ostacoli-energia-crescita): l'energia è un vincolo fisico che il mondo impone dopo la decisione, mentre $c(a)$ appartiene al criterio decisionale e rappresenta il prezzo che l'agente è disposto a pagare per informarsi. In sua assenza il radar, che offre sempre un information gain maggiore, verrebbe scelto quasi a ogni passo; grazie a esso, invece, viene preferito soltanto quando l'informazione che fornisce compensa davvero il costo.

#### 2.4.3 Dall'EFE alla scelta dell'azione

Una volta calcolata l'EFE delle cinque azioni, l'agente la converte in una distribuzione di probabilità per mezzo di una softmax con precisione $\gamma$:

$$\pi(a) = \frac{e^{-\gamma\  G(a)}}{\sum_{a'} e^{-\gamma\  G(a')}}$$

Con il valore adottato, $\gamma = 16$, la distribuzione si concentra in larga parte sull'azione di EFE minima. L'azione da eseguire viene quindi scelta in modo deterministico come quella con la probabilità più alta, il che rende il comportamento dell'agente riproducibile e permette di confrontare i due metodi a parità di condizioni. Le probabilità $\pi(a)$ vengono comunque registrate, perché danno un'indicazione di quanto l'agente fosse convinto della scelta compiuta.

#### Un esempio numerico

Per vedere il criterio all'opera conviene osservare i valori calcolati dall'agente in due situazioni, riportati nella [Tabella 2.4](#tabella-24). In entrambe il serpente si sta muovendo verso destra. Nella prima l'olfatto ha appena segnalato la direzione "destra" e la credenza è ancora incerta, con il 55% su "destra" e il 15% su ciascuna delle altre direzioni; nella seconda l'agente è ormai quasi certo che la mela si trovi a destra, con una probabilità del 94%.

<a id="tabella-24"></a>

| Azione | IG (incerto) | PG (incerto) | EFE (incerto) | IG (sicuro) | PG (sicuro) | EFE (sicuro) |
|---|---|---|---|---|---|---|
| su | 0,18 | −2,00 | 1,82 | 0,10 | −2,02 | 1,92 |
| giù | 0,19 | −2,00 | 1,82 | 0,11 | −2,02 | 1,91 |
| sinistra | 0,15 | −2,19 | 2,04 | 0,03 | −2,46 | 2,44 |
| destra | 0,18 | −1,75 | 1,56 | 0,09 | −1,44 | **1,35** |
| radar | 1,09 | −2,45 | **1,36** | 0,61 | −2,14 | 1,53 |

*Tabella 2.4 – Information gain, guadagno pragmatico ed EFE delle cinque azioni in due situazioni*

Quando la credenza è incerta, l'information gain del radar supera di gran lunga quello delle mosse e riesce a compensarne il costo: il radar diventa l'azione con l'EFE più bassa e l'agente sceglie di informarsi, con una probabilità del 96%. Quando invece la credenza è già concentrata, resta poco da scoprire e l'information gain del radar diminuisce, mentre la mossa verso destra acquista valore pragmatico; è quindi quest'ultima a essere scelta, con una probabilità del 95%. Uno stesso criterio dà così luogo a comportamenti diversi in base a quanto l'agente sa, senza che occorra fissare in anticipo una regola su quando ricorrere al radar.


### 2.5 Inferenza ammortizzata: PosteriorNet

Per il Metodo Inferenza esplicita non servono strumenti diversi da quelli già presentati, dal momento che si tratta semplicemente di applicare il teorema di Bayes al modello generativo descritto nella [sezione 2.2](#22-modello-generativo-del-serpente). Il Metodo Inferenza ammortizzata introduce invece alcuni elementi nuovi, a cui è dedicata questa sezione.

Il principio su cui si fonda è quello di rinunciare all'aggiornamento bayesiano ripetuto a ogni passo e di affidarsi a una funzione appresa, capace di restituire direttamente la credenza a partire dai dati disponibili. L'aggettivo "ammortizzata" fa riferimento proprio a questo: il costo dell'inferenza viene in buona parte anticipato nella fase di apprendimento, e una volta addestrata la funzione fornisce la credenza con un solo calcolo, senza dover combinare in modo esplicito prior e likelihood. In questo lavoro tale funzione è una rete neurale, chiamata PosteriorNet, i cui parametri sono indicati con $\theta$:

$$q_\theta(s_t \mid o_t, a_{t-1}) = \text{softmax}\big(f_\theta(x_t)\big)$$

La rete $f_\theta$ produce un valore per ciascuna delle quattro direzioni, che la softmax converte in una distribuzione di probabilità. In ingresso riceve il vettore $x_t$, nel quale sono raccolte le informazioni di cui l'agente dispone al passo corrente: la lettura dell'olfatto, quella del radar quando c'è, la maschera $m_t$ che ne segnala la presenza e la mossa compiuta al passo precedente. Letture e mossa sono espresse in codifica one-hot, cioè come vettori con un unico elemento pari a 1 e tutti gli altri pari a 0, e quando il radar non ha letto il vettore corrispondente è formato da soli zeri. Nel complesso l'ingresso si compone di tredici elementi: quattro per l'olfatto, quattro per il radar, uno per la maschera e quattro per la mossa precedente.

Ne risulta un'architettura di tipo ibrido. A essere subsimbolica è soltanto la parte inferenziale, affidata ai parametri appresi della rete; tutto il resto, dalle matrici di transizione alle preferenze fino alla scelta dell'azione tramite EFE, rimane esplicito, ispezionabile e identico a quello del Metodo Inferenza esplicita.

#### 2.5.1 Addestramento supervisionato

Poiché il mondo conosce in ogni momento la direzione reale della mela, questa informazione può essere sfruttata come etichetta per addestrare la rete in modo supervisionato. Si vuole che la credenza prodotta dalla rete attribuisca una probabilità alta alla direzione corretta, e questo obiettivo si traduce nella funzione di perdita di cross-entropy:

$$\mathcal{L}(\theta) = -\ln q_\theta(s^\star_t \mid o_t, a_{t-1})$$

Qui $s^\star_t$ indica la direzione in cui si trovava effettivamente la mela quando è stata generata l'osservazione $o_t$. La perdita assume valori bassi se la rete assegna alla direzione corretta una probabilità prossima a 1, e cresce man mano che tale probabilità diminuisce. I parametri vengono aggiornati in modo da ridurla, e l'addestramento si svolge online, mentre il gioco procede.

La direzione reale della mela serve però soltanto all'apprendimento. L'agente non vi ha mai accesso nel momento in cui sceglie l'azione, e la decisione si basa esclusivamente sulla credenza prodotta dalla rete. Grazie a questa separazione il confronto con il Metodo Inferenza esplicita resta equo, perché entrambi gli agenti prendono le proprie decisioni a partire dalle sole osservazioni.

#### 2.5.2 Assunzioni e limiti

Prima di analizzare il comportamento della PosteriorNet conviene chiarire su quali assunzioni si regge e quali limiti comporta.

Anzitutto, l'addestramento supervisionato presuppone che le etichette siano disponibili. Nel gioco ciò è garantito, perché la posizione della mela è nota al mondo; in un contesto reale come quello del drone, però, un'informazione simile potrebbe mancare, e l'apprendimento andrebbe impostato in forma non supervisionata, per esempio facendo minimizzare alla rete la stessa VFE.

Va poi considerato il cosiddetto amortization gap. La rete è in grado di rappresentare solo le funzioni che la sua architettura e i dati di addestramento le consentono, e la credenza che restituisce può quindi allontanarsi da quella ottimale ottenibile con l'aggiornamento esplicito. Come già osservato nella [sezione 2.3](#23-variational-free-energy-vfe), questo scarto si manifesta in una VFE mediamente più alta di quella del Metodo Inferenza esplicita.

Nel contesto del gioco, tuttavia, il limite che pesa di più è l'assenza di memoria. La rete stima la credenza guardando soltanto l'osservazione corrente e la mossa precedente, mentre l'aggiornamento bayesiano del Metodo Inferenza esplicita riparte ogni volta dalla credenza del passo prima e accumula, un passo dopo l'altro, gli indizi raccolti. Nel caso del drone la differenza contava poco, perché spesso una sola osservazione bastava a riconoscere lo stato. Nel gioco le cose stanno diversamente: l'olfatto è corretto appena nel 55% dei casi e una singola lettura non è sufficiente a capire dove si trovi la mela. È quindi lecito aspettarsi che, priva di un meccanismo di memoria, la PosteriorNet non riesca a eguagliare la precisione dell'inferenza esplicita.

C'è infine la questione dei dati. La qualità della credenza dipende da quanti esempi la rete ha potuto osservare, e nelle prime fasi del gioco questi sono ancora pochi, con il risultato che le stime risultano poco affidabili. Come spesso accade ai modelli neurali, inoltre, le probabilità prodotte possono non essere ben calibrate, apparendo più sicure o più incerte di quanto la situazione giustifichi. Per questa ragione, durante gli esperimenti, l'entropia e le altre grandezze inferenziali vengono monitorate anche per il Metodo Inferenza ammortizzata.


## Capitolo 3: Implementazione

### 3.1 Struttura del progetto
