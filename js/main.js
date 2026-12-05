// Campo di gioco
const COLS = 15;  // celle orizzontali
const ROWS = 15;  //celle verticali 
const CELL = 32;  // dimensione celle 

const POINTS = 1; // punti mangiando
const GROW = 100; // punti per allungarti

const START_OBSTACLES = 3; //ostacoli inizio game
const OBSTACLES_PER_FOOD = 1; // ostacoli in più per ogni tot mele mangiate
const MAX_OBSTACLES = 20; // limite massimo ostacoli

const canvas = document.getElementById("game"); // Cerca elemento con id="game" nel HTML e te lo restituisce
const ctx = canvas.getContext("2d"); // Strumento per disegnare sopra al canvas in 2D (webgl per il 3D)
canvas.width = COLS * CELL;  // Pixel di larghezza canvas 
canvas.height = ROWS * CELL; // Pixel di altezza canvas 

const scoreText = document.getElementById("score"); // score della partita

// Stato gioco (dopo il KO viene ripreparato per partire da zero)
let snake;
let dir;
let nextDir;
let score;
let applesEaten;  // mele mangiate nella partita
let food;
let obstacles;
let gameOver;   // true se sei KO

function newGame() {
  snake = [
    { x: 7, y: 7 },
    { x: 6, y: 7 },
    { x: 5, y: 7 },
  ];
  dir = { x: 1, y: 0 };
  nextDir = { x: 1, y: 0 };
  score = 0;
  applesEaten = 0;
  scoreText.textContent = score;
  gameOver = false;
  placeObstacles();
  food = randomFreeCell();
}

// riposizionamento ostacoli nelle nuove posizioni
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

// Tastiera
const KEYS = {
  ArrowUp:    { x: 0,  y: -1 },
  ArrowDown:  { x: 0,  y: 1 },
  ArrowLeft:  { x: -1, y: 0 },
  ArrowRight: { x: 1,  y: 0 },
};

// Esegue funzione quando viene premuto un tasto
document.addEventListener("keydown", (event) => {
  if (event.code === "Space") {
    event.preventDefault();
    if (gameOver) newGame();
    return;
  }
  const newDir = KEYS[event.key];
  if (!newDir) return;
  // blocco pagina, se schiaccio la freccia la pagina rimane ferma
  event.preventDefault();          
  // blocco inversione a U.
  const isOpposite = newDir.x === -dir.x && newDir.y === -dir.y;
  if (isOpposite) return;
  nextDir = newDir;
});

// Movimento
function move() {
  if (gameOver) return;
  // applico la direzione scelta, una volta per passo
   dir = nextDir;
  
  const newHead = {
    x: snake[0].x + dir.x,
    y: snake[0].y + dir.y,
  };
 
 // Se esce dal campo rientra dal lato opposto
  if (newHead.x >= COLS) newHead.x = 0;
  if (newHead.x < 0) newHead.x = COLS - 1;
  if (newHead.y >= ROWS) newHead.y = 0;
  if (newHead.y < 0) newHead.y = ROWS - 1;

  // KO se tocca ostacolo o il proprio corpo (non conto la coda)
  const body = snake.slice(0, -1);
  if (isIn(obstacles, newHead) || isIn(body, newHead)) {
    gameOver = true;
    return;
  }
   snake.unshift(newHead);
  const eats = newHead.x === food.x && newHead.y === food.y;
  if (eats) {
    const before = Math.floor(score / GROW_EVERY);
    score += POINTS_PER_FOOD;
    applesEaten++;
    const after = Math.floor(score / GROW_EVERY);
    scoreText.textContent = score;
    placeObstacles();          // NUOVO: gli ostacoli cambiano posto
    food = randomFreeCell();

    // cresce solo quando supera un multiplo di 100 
    if (after > before) return; // non tolgo la coda: +1 di lunghezza
  }
  snake.pop();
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

  // schermata di KO
  if (gameOver) {
    ctx.fillStyle = "rgba(0, 0, 0, 0.7)";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#ffffff";
    ctx.textAlign = "center";
    ctx.font = "bold 48px Orbitron, sans-serif";
    ctx.fillText("KO", canvas.width / 2, canvas.height / 2 - 10);
    ctx.font = "16px system-ui, sans-serif";
    ctx.fillText("Punteggio: " + score + "  ·  Premi Spazio", canvas.width / 2, canvas.height / 2 + 30);
   }
  }

// Ciclo del gioco
draw();
setInterval(() => {
  move();
  draw();
}, 150);
