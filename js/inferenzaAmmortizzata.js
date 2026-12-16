
// Metodo B: inferenza ammortizzata con PosteriorNet + EFE
// Una rete neurale stima direttamente il belief: q_theta(s_t | o_t, a_{t-1}) = softmax(f_theta(x_t))
// con una sola forward-pass, al posto dell'aggiornamento bayesiano.
//
// Addestramento online e supervisionato:
//   - campioni (x_t, stato di riferimento) in un replay buffer a capacità finita
//   - mini-batch casuali dal buffer
//   - loss di cross-entropy  L(theta) = -log q_theta(s* | x_t)
// Lo stato vero (dove si trova davvero la mela) è usato SOLO come etichetta di training, mai per decidere.
// Selezione dell'EFE classica


// Feature design 
// x_t = [ one-hot(olfatto), one-hot(radar) (tutti 0 se assente), m_t, one-hot(mossa_{t-1}) ]
function one_hot(i, n) {
  const v = Array(n).fill(0);
  if (i !== null && i !== undefined) v[i] = 1;
  return v;
}

function feature(o, mossa_prec) {
  const olfatto = one_hot(o.olfatto, AI.N_STATI);                     // direzione indicata dall'olfatto
  const radar = one_hot(o.m === 1 ? o.radar : null, AI.N_STATI);      // 0 se il radar non ha letto
  const m = [o.m];                                                    // maschera del radar
  const mossa = one_hot(mossa_prec, 4);                               // mossa precedente
  return [...olfatto, ...radar, ...m, ...mossa];
}

const N_FEATURE = AI.N_STATI + AI.N_STATI + 1 + 4;

// numero casuale con distribuzione normale 
function randn() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// La rete: MLP a un livello nascosto, softmax sui 4 stati 
class PosteriorNet {
  constructor(n_in = N_FEATURE, n_hid = 32, n_out = AI.N_STATI, lr = 3e-3) {
    const matrice = (righe, colonne, scala) =>
      Array.from({ length: righe }, () => Array.from({ length: colonne }, () => randn() * scala));
    this.p = {
      W1: matrice(n_hid, n_in, Math.sqrt(2 / n_in)),
      b1: Array(n_hid).fill(0),
      W2: matrice(n_out, n_hid, Math.sqrt(1 / n_hid)),
      b2: Array(n_out).fill(0),
    };
    // stato dell'ottimizzatore Adam (stessa forma dei parametri, tutto a 0)
    const zeri = (x) => (Array.isArray(x[0]) ? x.map((r) => r.map(() => 0)) : x.map(() => 0));
    this.m = {};
    this.v = {};
    for (const k in this.p) {
      this.m[k] = zeri(this.p[k]);
      this.v[k] = zeri(this.p[k]);
    }
    this.t = 0;
    this.lr = lr;
  }

  // Forward: la rete guarda cosa sente il serpente (x) e dice subito dove pensa che sia la mela (q), senza usare Bayes.
  forward(x) {
    const { W1, b1, W2, b2 } = this.p;
    const h = W1.map((riga, j) => Math.tanh(riga.reduce((s, w, k) => s + w * x[k], b1[j])));
    const z = W2.map((riga, i) => riga.reduce((s, w, j) => s + w * h[j], b2[i]));
    return { q: AI.softmax(z), h };
  }

  // Un passo di discesa del gradiente sulla cross-entropy media del mini-batch
  train_step(X, y) {
    const n = y.length;
    const { W1, W2 } = this.p;
    const g = {
      W1: W1.map((r) => r.map(() => 0)),
      b1: this.p.b1.map(() => 0),
      W2: W2.map((r) => r.map(() => 0)),
      b2: this.p.b2.map(() => 0),
    };
    let loss = 0;

    for (let e = 0; e < n; e++) {
      const x = X[e];
      const { q, h } = this.forward(x);
      loss -= Math.log(Math.max(q[y[e]], AI.EPS)) / n;

      // softmax + cross-entropy: dL/dz = q - onehot(y)
      const dz = q.map((qi, i) => (qi - (i === y[e] ? 1 : 0)) / n);
      for (let i = 0; i < dz.length; i++) {
        g.b2[i] += dz[i];
        for (let j = 0; j < h.length; j++) g.W2[i][j] += dz[i] * h[j];
      }
      for (let j = 0; j < h.length; j++) {
        let dh = 0;
        for (let i = 0; i < dz.length; i++) dh += dz[i] * W2[i][j];
        dh *= 1 - h[j] * h[j];
        g.b1[j] += dh;
        for (let k = 0; k < x.length; k++) g.W1[j][k] += dh * x[k];
      }
    }

    // Adam
    this.t += 1;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const aggiorna = (p, gr, m, v) => {
      const mNuovo = beta1 * m + (1 - beta1) * gr;
      const vNuovo = beta2 * v + (1 - beta2) * gr * gr;
      const mh = mNuovo / (1 - beta1 ** this.t);
      const vh = vNuovo / (1 - beta2 ** this.t);
      return [p - (this.lr * mh) / (Math.sqrt(vh) + 1e-8), mNuovo, vNuovo];
    };
    for (const k in this.p) {
      if (Array.isArray(this.p[k][0])) {
        for (let i = 0; i < this.p[k].length; i++) {
          for (let j = 0; j < this.p[k][i].length; j++) {
            [this.p[k][i][j], this.m[k][i][j], this.v[k][i][j]] =
              aggiorna(this.p[k][i][j], g[k][i][j], this.m[k][i][j], this.v[k][i][j]);
          }
        }
      } else {
        for (let i = 0; i < this.p[k].length; i++) {
          [this.p[k][i], this.m[k][i], this.v[k][i]] =
            aggiorna(this.p[k][i], g[k][i], this.m[k][i], this.v[k][i]);
        }
      }
    }
    return loss;
  }
}

// Replay buffer a capacità finita 
class ReplayBuffer {
  constructor(capacita = 2000) {
    this.X = [];
    this.y = [];
    this.capacita = capacita;
  }

  aggiungi(x, y) {
    this.X.push(x);
    this.y.push(y);
    if (this.y.length > this.capacita) { // i campioni più vecchi vengono cancellati
      this.X.shift();
      this.y.shift();
    }
  }

  campiona(n) {
    const Xb = [];
    const yb = [];
    for (let i = 0; i < n; i++) {
      const idx = Math.floor(Math.random() * this.y.length);
      Xb.push(this.X[idx]);
      yb.push(this.y[idx]);
    }
    return [Xb, yb];
  }

  get length() {
    return this.y.length;
  }
}

// Agente con inferenza ammortizzata 
class AgentePosteriorNet {
  constructor(batch = 32, aggiornamenti_per_step = 1) {
    this.net = new PosteriorNet();
    this.buffer = new ReplayBuffer();
    this.batch = batch;
    this.aggiornamenti = aggiornamenti_per_step;
    this.q = AI.D.slice();   // ultima credenza (parte da 25% per direzione)
    this.ultima_loss = null;
    this.passi_training = 0;
  }

  aggiorna(o, mossa_prec, nuovo_inizio, stato_vero) {
    const x = feature(o, mossa_prec);

    // inferenza ammortizzata: UNA forward-pass
    // si misura il tempo della sola forward-pass (il training non fa parte dell'inferenza)
    const t0 = performance.now();
    const q = AI.normalizza(this.net.forward(x).q);
    this.ultimo_tempo = performance.now() - t0;

    // training online supervisionato
    // Etichetta: la direzione vera della mela quando è stata generata o_t.
    // Serve solo per il training, mai per decidere.
    this.buffer.aggiungi(x, stato_vero);
    if (this.buffer.length >= this.batch) {
      for (let k = 0; k < this.aggiornamenti; k++) {
        const [Xb, yb] = this.buffer.campiona(this.batch);
        this.ultima_loss = this.net.train_step(Xb, yb);
        this.passi_training++;
      }
    }

    // monitoraggio diagnostico: prior e likelihood servono SOLO per calcolare la VFE confrontabile con il Metodo A, la rete non li usa
    const prior = nuovo_inizio ? AI.D.slice() : AI.prior_predittivo(this.q, mossa_prec, mossa_prec);
    const log_L = AI.log_likelihood(o);
    this.q = q;
    return { q, prior, log_L };
  }
}

