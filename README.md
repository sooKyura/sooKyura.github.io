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
