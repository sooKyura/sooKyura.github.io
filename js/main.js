// Campo di gioco
const COLS = 15;  // celle orizzontali
const ROWS = 15;  //celle verticali 
const CELL = 32;  // dimensione celle 

const canvas = document.getElementById("game"); // Cerca elemento con id="game" nel HTML e te lo restituisce
const ctx = canvas.getContext("2d"); // Strumento per disegnare sopra al canvas in 2D (webgl per il 3D)
canvas.width = COLS * CELL;  // Pixel di larghezza canvas 
canvas.height = ROWS * CELL; // Pixel di altezza canvas 

// Agente (serpente)
let snake = [
  { x: 7, y: 7 },  // testa
  { x: 6, y: 7 },
  { x: 5, y: 7 },  // coda
];

// Promemoria movimenti
// destra = {x: 1, y: 0}   sinistra = {x: -1, y: 0}
// giù    = {x: 0, y: 1}   su       = {x: 0, y: -1}
let dir = { x: 1, y: 0 }; // direzione attuale
let nextDir = { x: 1, y: 0 }; // direzione prossima

// Tastiera
const KEYS = {
  ArrowUp:    { x: 0,  y: -1 },
  ArrowDown:  { x: 0,  y: 1 },
  ArrowLeft:  { x: -1, y: 0 },
  ArrowRight: { x: 1,  y: 0 },
};

// Esegue funzione quando viene premuto un tasto
document.addEventListener("keydown", (event) => {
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
  // applico la direzione scelta, una volta per passo
   dir = nextDir;
  
  const newHead = {
    x: snake[0].x + dir.x,
    y: snake[0].y + dir.y,
  };
  snake.unshift(newHead); // aggiungo all'inizio della lista
  snake.pop();  // tolgo l'ultimo elemento

 // Se esce dal campo rientra dal lato opposto
  if (snake[0].x >= COLS) snake[0].x = 0;
  if (snake[0].x < 0) snake[0].x = COLS - 1;
  if (snake[0].y >= ROWS) snake[0].y = 0;
  if (snake[0].y < 0) snake[0].y = ROWS - 1;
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

  // Serpente
    snake.forEach((part, i) => {
      ctx.fillStyle = i === 0 ? "#ffffff" : "#bbbbbb"; // testa più chiara
      ctx.fillRect(part.x * CELL + 2, part.y * CELL + 2, CELL - 4, CELL - 4);
    });
  }

// Ciclo del gioco
draw();
setInterval(() => {
  move();
  draw();
}, 150);
