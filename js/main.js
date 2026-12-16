
// Il mondo e il ciclo mondo -> agente -> attuatore

// Campo di gioco
const COLS = 15;  // celle orizzontali
const ROWS = 15;  //celle verticali 
const CELL = 32;  // dimensione celle 

const POINTS = 1; // punti mangiando
const GROW = 5; // punti per allungarti

const START_OBSTACLES = 3; //ostacoli inizio game
const OBSTACLES_PER_FOOD = 2; // ostacoli in più per ogni tot mele mangiate
const MAX_OBSTACLES = 40; // limite massimo ostacoli

const ENERGIA_INIZIALE = 20;   // energia del serpente 
const ENERGIA_PER_MELA = 5;    // mangiare ricarica l'energia

const canvas = document.getElementById("game"); // Cerca elemento con id="game" nel HTML e te lo restituisce
const ctx = canvas.getContext("2d"); // Strumento per disegnare sopra al canvas in 2D (webgl per il 3D)
canvas.width = COLS * CELL;  // Pixel di larghezza canvas 
canvas.height = ROWS * CELL; // Pixel di altezza canvas 

const scoreText = document.getElementById("score"); // score della partita
const infoText = document.getElementById("info");   // cosa sta facendo l'agente

// Note dell'artbook: aggiornamento dinamico dei valori delle regole 
document.getElementById("notaCrescita").textContent = `${GROW / POINTS} mele`;
document.getElementById("notaOstacoli").textContent = `+${OBSTACLES_PER_FOOD}`;
const nOstacoli = OBSTACLES_PER_FOOD;
document.getElementById("fraseOstacoli").textContent =
  (nOstacoli === 1 ? "ne compare uno in più" : `ne compaiono ${nOstacoli} in più`) +
  ` (fino a un massimo di ${MAX_OBSTACLES})`;    

// Pannello "cosa pensa l'agente"
const pannello = {
  sente: document.getElementById("pSente"),
  crede: document.getElementById("pCrede"),
  decide: document.getElementById("pDecide"),
  perche: document.getElementById("pPerche"),
};

// Direzioni: (0 su, 1 giu, 2 sinistra, 3 destra)
const PASSI = [
  { x: 0, y: -1 },  // su
  { x: 0, y: 1 },   // giu
  { x: -1, y: 0 },  // sinistra
  { x: 1, y: 0 },   // destra
];

// Stato gioco (dopo il KO viene ripreparato per partire da zero)
let snake;
let dir;  // direzione attuale
let score;
let applesEaten;  // mele mangiate nella partita
let food;
let obstacles;
let gameOver;   // true se sei KO
let energia;
let radarAttivo;   // one-shot (il radar legge solo al passo successivo)

// Stato dell'agente
let agente = null;      // null finché non si preme un pulsante
let creaAgente = null;  // funzione che crea un agente nuovo 
let mossaPrec;          // la mossa fatta al passo prima 
let nuovoInizio;        // true se la mela è nuova: il prior torna D
let belief = AI.D.slice();
let timerKO = null; // timer della nuova partita dopo un KO
let ultimaAzione = null;
let ultimaOss = null;
let ultimaDecisione = null;  // EFE e probabilità di ogni azione 
let ultimaScelta = null;     // azione scelta dall'agente, prima dei vincoli

function newGame() {
  snake = [
    { x: 7, y: 7 },
    { x: 6, y: 7 },
    { x: 5, y: 7 },
  ];
  dir = AI.DESTRA;
  score = 0;
  applesEaten = 0;
  scoreText.textContent = score;
  gameOver = false;
  energia = ENERGIA_INIZIALE;
  radarAttivo = false;
  food = null;
  obstacles = [];
  placeObstacles();
  food = randomFreeCell();
  mossaPrec = dir;
  nuovoInizio = true;
  belief = AI.D.slice();
  ultimaAzione = null;
}

// Riposizionamento ostacoli nelle nuove posizioni
function placeObstacles() {
  const count = Math.min(
    START_OBSTACLES + applesEaten * OBSTACLES_PER_FOOD,
    MAX_OBSTACLES
  );
  obstacles = [];              
  for (let i = 0; i < count; i++) {
    obstacles.push(randomFreeCell());
  }
}

// Funzioni aiuto
function isIn(list, c) {
  return list.some((p) => p.x === c.x && p.y === c.y);
}

function randomFreeCell() {
  const head = snake[0];
  while (true) {
    const cell = {
      x: Math.floor(Math.random() * COLS),
      y: Math.floor(Math.random() * ROWS),
    };
    const distance = Math.abs(cell.x - head.x) + Math.abs(cell.y - head.y);
    const nearHead = distance <= 3;
    const taken =
      isIn(snake, cell) ||
      isIn(obstacles, cell) ||
      (food && cell.x === food.x && cell.y === food.y) ||
      nearHead;
    if (!taken) return cell;
  }
}

/* Usare solo questo se si vogliono muri passanti
function cellaDopo(mossa) {
  return {
    x: (snake[0].x + PASSI[mossa].x + COLS) % COLS,
    y: (snake[0].y + PASSI[mossa].y + ROWS) % ROWS,
  };
}
*/

// Cella in cui finisce la testa facendo una mossa (può essere fuori dal campo)
function cellaDopo(mossa) {
  return {
    x: snake[0].x + PASSI[mossa].x,
    y: snake[0].y + PASSI[mossa].y,
  };
}

// true se la cella è fuori dal campo, cioè contro il muro
function fuoriCampo(c) {
  return c.x < 0 || c.y < 0 || c.x >= COLS || c.y >= ROWS;
}

// STATO NASCOSTO 
// Dove si trova la mela rispetto alla testa (l'agente non lo vede).
// Con i bordi passanti si usa la distanza più corta; vince l'asse più lontano.
function statoVero() {
  const head = snake[0];
  /* Usare questi al posto degli altri 2 sotto se si vogliono muri passanti
  const dx = ((food.x - head.x + Math.floor(COLS / 2)) % COLS + COLS) % COLS - Math.floor(COLS / 2);
  const dy = ((food.y - head.y + Math.floor(ROWS / 2)) % ROWS + ROWS) % ROWS - Math.floor(ROWS / 2);
  */
  const dx = food.x - head.x;  
  const dy = food.y - head.y;
  if (Math.abs(dx) >= Math.abs(dy)) return dx > 0 ? AI.DESTRA : AI.SINISTRA;
  return dy > 0 ? AI.GIU : AI.SU;
}

// MODULO SENSORIALE 
// o_t = [olfatto] oppure [olfatto, radar]
function osserva() {
  const s = statoVero();
  const olfatto = AI.scegli(AI.colonna(AI.A_OLFATTO, s), Math.random);
  if (radarAttivo) {
    const radar = AI.scegli(AI.colonna(AI.A_RADAR, s), Math.random);
    radarAttivo = false; // one-shot
    return { olfatto, radar, m: 1 };
  }
  return { olfatto, radar: null, m: 0 };
}

// VINCOLI FISICI POST-DECISIONE 
function sicura(mossa) {
  if (mossa === AI.OPPOSTA[dir]) return false;          // niente inversione a U
  const c = cellaDopo(mossa);
 // return !isIn(obstacles, c) && !isIn(snake.slice(0, -1), c); se si vuole i muri passanti 
  return !fuoriCampo(c) && !isIn(obstacles, c) && !isIn(snake.slice(0, -1), c);
}

// Il metodo decide, il mondo applica i limiti fisici DOPO la decisione:
//  - radar senza energia -> si prosegue dritto senza radar
//  - mossa contro ostacolo/corpo -> la prossima azione preferita dall'agente
function vincoli(a, preferenze) {
  if (a === AI.RADAR && energia < AI.COSTO_ENERGIA[AI.RADAR]) a = dir;
  if (sicura(AI.mossa_effettiva(a, dir))) return a;
  for (const alt of preferenze) {
    if (alt === AI.RADAR && energia < AI.COSTO_ENERGIA[AI.RADAR]) continue;
    if (sicura(AI.mossa_effettiva(alt, dir))) return alt;
  }
  return a; // nessuna via d'uscita: KO
}

// ATTUATORE
// Applica l'azione e fa evolvere il mondo di un passo
// Restituisce l'evento: null, "mangiato" o "ko"
function applica(a) {
  energia -= AI.COSTO_ENERGIA[a];
  if (a === AI.RADAR) radarAttivo = true;
  dir = AI.mossa_effettiva(a, dir);

  const newHead = cellaDopo(dir);

  // KO se tocca ostacolo o il proprio corpo (non conta la coda) con muri passanti
  // if (isIn(obstacles, newHead) || isIn(snake.slice(0, -1), newHead)) {
  
  // KO se tocca il muro, un ostacolo o il proprio corpo (non conta la coda)
  if (fuoriCampo(newHead) || isIn(obstacles, newHead) || isIn(snake.slice(0, -1), newHead)) {
    gameOver = true;
    //setTimeout(() => {
    // newGame();
    //  if (creaAgente) agente = creaAgente(); // l'agente riparte da zero
    // }, 1500);
    // nuova partita dopo 1,5 secondi: l'agente resta lo stesso, così la PosteriorNet non dimentica quello che ha imparato
    timerKO = setTimeout(newGame, 1500);
    return "ko";
  }

  snake.unshift(newHead);
  const eats = newHead.x === food.x && newHead.y === food.y;
  if (eats) {
    const before = Math.floor(score / GROW);
    score += POINTS;
    applesEaten++;
    energia += ENERGIA_PER_MELA;
    const after = Math.floor(score / GROW);
    scoreText.textContent = score;
    placeObstacles(); // gli ostacoli cambiano posto
    food = randomFreeCell();
    if (after <= before) snake.pop(); // cresce solo ogni 100 punti
    return "mangiato";
  }
  snake.pop();
  return null;
}

// CICLO mondo -> agente -> attuatore 
function step() {
  if (!agente || gameOver) return;

  // serve SOLO alla PosteriorNet come etichetta di training
  const sv = statoVero(); 
  // il mondo produce l'osservazione
  const o = osserva();
  ultimaOss = o;

  // l'agente aggiorna la credenza q(s)  (qui differiscono i metodi)
  // si misura anche quanto tempo impiega (metrica di costo)
  const t0 = performance.now();
  const { q, prior, log_L } = agente.aggiorna(o, mossaPrec, nuovoInizio, sv);
  // per la PosteriorNet conta solo la forward-pass, misurata dentro l'agente
  const tempoInferenza = agente.ultimo_tempo ?? performance.now() - t0;
  belief = q;

  // l'agente sceglie l'azione con l'EFE (uguale per tutti i metodi)
  const { a: aScelta, d } = AI.seleziona_azione(q, dir);
  const preferenze = AI.AZIONI.slice().sort((x, y) => d.pi[y] - d.pi[x]);

  // vincoli fisici e attuatore
  const a = vincoli(aScelta, preferenze);
  ultimaDecisione = d;
  ultimaScelta = aScelta;
  ultimaAzione = a;
  mossaPrec = AI.mossa_effettiva(a, dir);
  const evento = applica(a);
  nuovoInizio = evento !== null;

  // REGISTRO: salva le metriche di questo passo (Tabella 1.4 della tesi)
  const f = AI.vfe(q, prior, log_L);
  let piuProbabile = 0;
  for (let i = 1; i < q.length; i++) if (q[i] > q[piuProbabile]) piuProbabile = i;
  const riga = {
    stato_vero: AI.STATI[sv],
    olfatto: AI.STATI[o.olfatto],
    radar: o.m === 1 ? AI.STATI[o.radar] : "",
    m: o.m,
    q_su: q[AI.SU], q_giu: q[AI.GIU], q_sinistra: q[AI.SINISTRA], q_destra: q[AI.DESTRA],
    credenza_corretta: piuProbabile === sv ? 1 : 0,
    entropia: AI.entropia(q),
    vfe: f.vfe, accuracy: f.accuracy, complexity: f.complexity,
    azione_scelta: AI.NOMI_AZIONI[aScelta],
    azione: AI.NOMI_AZIONI[a],
    vincolo: a !== aScelta ? 1 : 0,
    evento: evento || "",
    punteggio: score,
    energia: energia,
    tempo_inferenza_ms: tempoInferenza,
    loss: agente.ultima_loss ?? "",
  };
  AI.AZIONI.forEach((x, i) => {
    riga["efe_" + AI.NOMI_AZIONI[x]] = d.efe[i];
    riga["p_" + AI.NOMI_AZIONI[x]] = d.pi[i];
  });
  Registro.aggiungi(riga);

  aggiornaInfo();
}

function aggiornaInfo() {
  let best = 0;
  for (let i = 1; i < belief.length; i++) if (belief[i] > belief[best]) best = i;
   infoText.textContent = `Energia: ${energia}`;
  if (agente.passi_training !== undefined) {
    infoText.textContent += `  ·  Addestramento della rete: ${agente.passi_training} passi`;
  }
   aggiornaPannello(best);
}

// PANNELLO: cosa sente, cosa crede, cosa decide, perché 
const NOMI_BELLI = ["su", "giù", "sinistra", "destra", "radar"];

function barra(etichetta, valore, testo, evidenziata) {
  return `<div class="riga${evidenziata ? " scelta" : ""}">
    <span class="etichetta">${etichetta}</span>
    <span class="barra"><span style="width:${Math.round(valore * 100)}%"></span></span>
    <span class="valore">${testo}</span>
  </div>`;
}

function aggiornaPannello(best) {
 // cosa sente (osservazioni)
  const o = ultimaOss;
  let testoRadar;
  if (o.m === 1) {
    testoRadar = `📡 Radar: la mela è <b>${NOMI_BELLI[o.radar]}</b> <small>(acceso al passo prima, giusto il 95% delle volte)</small>`;
  } else {
    testoRadar = `📡 Radar: nessuna lettura in questo passo`;
  }
  if (ultimaAzione === AI.RADAR) {
    testoRadar += `<br>🟡 <b>Acceso adesso</b>: la lettura arriverà al prossimo passo`;
  }
  pannello.sente.innerHTML =
    `👃 Olfatto: la mela è <b>${NOMI_BELLI[o.olfatto]}</b> <small>(giusto solo il 55% delle volte)</small><br>` +
    testoRadar;

  // cosa crede (belief q)
  pannello.crede.innerHTML = belief
    .map((p, s) => barra(NOMI_BELLI[s], p, Math.round(p * 100) + "%", s === best))
    .join("");

  // cosa decide (EFE e probabilità di ogni azione)
  const d = ultimaDecisione;
  pannello.decide.innerHTML = AI.AZIONI
    .map((a, i) => barra(NOMI_BELLI[a], d.pi[i], "EFE " + d.efe[i].toFixed(2), a === ultimaScelta))
    .join("");

  // perche
  const sicurezza = Math.round(belief[best] * 100);
  let frase;
  if (ultimaScelta === AI.RADAR) {
    frase = `Non è abbastanza sicuro (al massimo ${sicurezza}% su "${NOMI_BELLI[best]}"): ` +
      `usa il <b>radar</b> per informarsi prima di muoversi. È un'<b>azione epistemica</b>: ` +
      `il guadagno di informazione vale più del costo.`;
  } else {
    frase = `È sicuro al ${sicurezza}% che la mela sia "${NOMI_BELLI[best]}": ` +
      `va <b>${NOMI_BELLI[ultimaScelta]}</b>. È un'<b>azione pragmatica</b>: ` +
      `lo avvicina a ciò che preferisce, sentire la mela davanti.`;
  }
  if (ultimaAzione !== ultimaScelta) {
   // frase += `<br>⚠️ Ma la mossa scelta era impossibile (ostacolo, corpo o energia finita): ` +
    frase += `<br>⚠️ Ma la mossa scelta era impossibile (muro, ostacolo, corpo o energia finita): ` +
      `il mondo l'ha bloccata ed è stata eseguita <b>${NOMI_BELLI[ultimaAzione]}</b>.`;
  }
  pannello.perche.innerHTML = frase;
}

function svuotaPannello() {
  pannello.sente.innerHTML = "–";
  pannello.crede.innerHTML = "–";
  pannello.decide.innerHTML = "–";
  pannello.perche.innerHTML = "Premi un pulsante per far partire l'agente.";
}

// Creazione
function draw() {
  // colore canvas
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // linee della griglia
  ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
  for (let i = 1; i < COLS; i++) {
    ctx.beginPath();
    ctx.moveTo(i * CELL, 0);
    ctx.lineTo(i * CELL, canvas.height);
    ctx.stroke();
  }
  for (let i = 1; i < ROWS; i++) {
    ctx.beginPath();
    ctx.moveTo(0, i * CELL);
    ctx.lineTo(canvas.width, i * CELL);
    ctx.stroke();
  }

  // ostacoli
  obstacles.forEach((o) => {
    ctx.fillStyle = "#333";
    ctx.fillRect(o.x * CELL + 1, o.y * CELL + 1, CELL - 2, CELL - 2);
    ctx.strokeStyle = "#666";
    ctx.strokeRect(o.x * CELL + 1.5, o.y * CELL + 1.5, CELL - 3, CELL - 3);
  });

  // cibo
  ctx.fillStyle = "#ff2d75";
  ctx.beginPath();
  ctx.arc(food.x * CELL + CELL / 2, food.y * CELL + CELL / 2, CELL * 0.3, 0, Math.PI * 2);
  ctx.fill();

  // Serpente
    snake.forEach((part, i) => {
      ctx.fillStyle = i === 0 ? "#ffffff" : "#bbbbbb"; // testa più chiara
      ctx.fillRect(part.x * CELL + 2, part.y * CELL + 2, CELL - 4, CELL - 4);
    });

  // Credenza dell'agente: 4 frecce attorno alla testa
  if (agente) {
    const hx = snake[0].x * CELL + CELL / 2;
    const hy = snake[0].y * CELL + CELL / 2;
    belief.forEach((p, s) => {
      const len = CELL * (0.6 + 1.4 * p);
      ctx.strokeStyle = `rgba(0, 229, 255, ${0.15 + 0.85 * p})`;
      ctx.lineWidth = 2 + 4 * p;
      ctx.beginPath();
      ctx.moveTo(hx, hy);
      ctx.lineTo(hx + PASSI[s].x * len, hy + PASSI[s].y * len);
      ctx.stroke();
    });
    ctx.lineWidth = 1;
  }

  // Radar: cerchio giallo attorno alla testa quando l'agente lo usa
  if (agente && ultimaAzione === AI.RADAR) {
    ctx.strokeStyle = "#ffd60a";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(snake[0].x * CELL + CELL / 2, snake[0].y * CELL + CELL / 2, CELL * 1.2, 0, Math.PI * 2);
    ctx.stroke();
    ctx.lineWidth = 1;
  }

   // schermata iniziale
  if (!agente) {
    ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.font = "16px system-ui, sans-serif";
    ctx.fillText("Scegli un agente per iniziare", canvas.width / 2, canvas.height / 2);
  }

  // schermata di KO
  if (gameOver) {
    ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.font = "bold 48px Orbitron, sans-serif";
    ctx.fillText("KO", canvas.width / 2, canvas.height / 2 - 10);
    ctx.font = "16px system-ui, sans-serif";
   // ctx.fillText("Punteggio: " + score + "  ·  Premi Spazio", canvas.width / 2, canvas.height / 2 + 30);
    ctx.fillText("Punteggio: " + score + "  ·  Nuova partita...", canvas.width / 2, canvas.height / 2 + 30);
   }
  }

// PULSANTI 
// Ogni pulsante fa ripartire il gioco da zero con il suo agente
function avvia(funzioneCreaAgente, bottone) {
  creaAgente = funzioneCreaAgente;
  clearTimeout(timerKO);
  Registro.nuovaEsecuzione(bottone.id === "btnEsplicita" ? "esplicita" : "ammortizzata");
  newGame();
  agente = creaAgente();
  document.querySelectorAll(".agent-btn").forEach((b) => b.classList.remove("active"));
  bottone.classList.add("active");
  infoText.textContent = "L'agente sta pensando...";
  svuotaPannello();
  pausa = false;
  btnPausa.textContent = "Pausa";
}

const btnEsplicita = document.getElementById("btnEsplicita");
btnEsplicita.addEventListener("click", () => avvia(() => new AgenteBayes(), btnEsplicita));

const btnAmmortizzata = document.getElementById("btnAmmortizzata");
btnAmmortizzata.addEventListener("click", () => avvia(() => new AgentePosteriorNet(), btnAmmortizzata));

// VELOCITÀ, PAUSA E PASSO SINGOLO 
const sliderVelocita = document.getElementById("velocita");
const btnPausa = document.getElementById("btnPausa");
const btnPasso = document.getElementById("btnPasso");
let pausa = false;
let timer = null;

// Il cursore va da lento (sinistra) a veloce (destra)
function intervallo() {
  return 2100 - Number(sliderVelocita.value); // millisecondi tra un passo e l'altro
}

function avviaTimer() {
  clearInterval(timer);
  timer = setInterval(() => {
    if (!pausa) {
      step();
      draw();
    }
  }, intervallo());
}

sliderVelocita.addEventListener("input", avviaTimer);

btnPausa.addEventListener("click", () => {
  pausa = !pausa;
  btnPausa.textContent = pausa ? "Riprendi" : "Pausa";
});

// Un solo passo mette in pausa e avanza di uno
btnPasso.addEventListener("click", () => {
  pausa = true;
  btnPausa.textContent = "Riprendi";
  step();
  draw();
});

// RISULTATI: simulazione veloce, CSV e azzeramento
const btnVeloce = document.getElementById("btnVeloce");
const btnCSV = document.getElementById("btnCSV");
const btnAzzera = document.getElementById("btnAzzera");
const statoVeloce = document.getElementById("statoVeloce");

// Esegue molti passi senza aspettare il timer, a blocchi di 50 per non bloccare la pagina
function simulaVeloce(totale) {
  if (!agente) {
    alert("Prima scegli un agente con uno dei due pulsanti.");
    return;
  }
  pausa = true;
  btnPausa.textContent = "Riprendi";
  btnVeloce.disabled = true;
  let fatti = 0;
  function blocco() {
    for (let k = 0; k < 50 && fatti < totale; k++) {
      if (gameOver) {            // dopo un KO si riparte subito, senza aspettare 1,5 secondi
        clearTimeout(timerKO);
        newGame();
      }
      step();
      fatti++;
    }
    statoVeloce.textContent = `${fatti} / ${totale} passi`;
    if (fatti < totale) {
      setTimeout(blocco, 0);
    } else {
      draw();
      Registro.disegna();
      btnVeloce.disabled = false;
      statoVeloce.textContent = `Fatto: ${totale} passi`;
    }
  }
  blocco();
}

btnVeloce.addEventListener("click", () => simulaVeloce(Number(document.getElementById("passiVeloci").value)));
btnCSV.addEventListener("click", Registro.scaricaCSV);
btnAzzera.addEventListener("click", Registro.azzera);

// Ciclo del gioco
newGame();
Registro.disegna();
svuotaPannello();
draw();
avviaTimer()
