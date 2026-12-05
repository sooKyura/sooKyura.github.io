

// Traduzione in JavaScript di activeInference.py:

const AI = (() => {
  
  // VARIABILI DI PROBLEMA 

  // Stato nascosto: dove si trova la mela rispetto alla testa
  const STATI = ["su", "giu", "sinistra", "destra"];
  const N_STATI = STATI.length;
  const SU = 0, GIU = 1, SINISTRA = 2, DESTRA = 3;

  // Azioni: 4 mosse (pragmatiche) + radar (epistemica)
  const AZIONI = [0, 1, 2, 3, 4];
  const NOMI_AZIONI = { 0: "su", 1: "giu", 2: "sinistra", 3: "destra", 4: "radar" };
  const RADAR = 4;

  const EPS = 1e-12; // clamp inferiore per likelihood e belief

  // Osservazioni
  const P_OLFATTO_GIUSTO = 0.55; // l'olfatto indica la direzione giusta il 55% delle volte
  const P_RADAR_GIUSTO = 0.95;   // il radar quasi sempre

  // Costi (uno per ogni azione)
  const COSTO_ENERGIA = [0, 0, 0, 0, 1.0]; // solo il radar costa
  const COSTO_EFE = [0, 0, 0, 0, 0.7];     // il radar "pesa" nella decisione

  const GAMMA = 16.0; // precisione della softmax sulle azioni
  const N_MC = 64;    // campioni Monte Carlo per stimare l'IG

  // FUNZIONI BASE 
  
  const somma = (v) => v.reduce((a, b) => a + b, 0);

  function normalizza(p) {
    const c = p.map((x) => Math.max(x, EPS));
    const s = somma(c);
    return c.map((x) => x / s);
  }

  function entropia(q) {
    // H(q) = -sum q log q
    return -somma(q.map((x) => Math.max(x, EPS) * Math.log(Math.max(x, EPS))));
  }

  function kl(q, p) {
    // KL(q || p)
    return somma(q.map((qi, i) => {
      const a = Math.max(qi, EPS);
      const b = Math.max(p[i], EPS);
      return a * (Math.log(a) - Math.log(b));
    }));
  }

  function softmax(x) {
    const m = Math.max(...x);
    const e = x.map((v) => Math.exp(v - m));
    const s = somma(e);
    return e.map((v) => v / s);
  }

  // MODELLO GENERATIVO DELL'AGENTE 

  // Likelihood p(o|s): matrici A, con A[o][s] = p(o | s)
  function matrice_A(p_giusto) {
    const p_sbagliato = (1 - p_giusto) / (N_STATI - 1);
    const A = [];
    for (let o = 0; o < N_STATI; o++) {
      A.push([]);
      for (let s = 0; s < N_STATI; s++) A[o].push(o === s ? p_giusto : p_sbagliato);
    }
    return A;
  }

  const A_OLFATTO = matrice_A(P_OLFATTO_GIUSTO); // sempre disponibile
  const A_RADAR = matrice_A(P_RADAR_GIUSTO);     // solo dopo l'azione radar

  // log p(o|s) = log A_olfatto[olfatto][s] + m * log A_radar[radar][s]
  function log_likelihood(o) {
    const ll = [];
    for (let s = 0; s < N_STATI; s++) {
      let v = Math.log(A_OLFATTO[o.olfatto][s]);
      if (o.m === 1) v += Math.log(A_RADAR[o.radar][s]);
      ll.push(Math.max(v, Math.log(EPS)));
    }
    return ll;
  }

  // Matrici di transizione B: B[mossa][i][j] = p(s_{t+1} = i | s_t = j, mossa)
  const OPPOSTA = { [SU]: GIU, [GIU]: SU, [SINISTRA]: DESTRA, [DESTRA]: SINISTRA };
  const LATI = {
    [SU]: [SINISTRA, DESTRA], [GIU]: [SINISTRA, DESTRA],
    [SINISTRA]: [SU, GIU], [DESTRA]: [SU, GIU],
  };

  function matrice_B(mossa) {
    const B = Array.from({ length: N_STATI }, () => Array(N_STATI).fill(0));
    for (let s = 0; s < N_STATI; s++) {       // s = colonna = stato di partenza
      if (s === mossa) {                      // vado verso la mela
        B[s][s] = 0.85;
        for (const lato of LATI[mossa]) B[lato][s] = 0.075;
      } else if (s === OPPOSTA[mossa]) {      // mi allontano: resta dietro
        B[s][s] = 1.0;
      } else {                                // la mela è di lato
        B[s][s] = 0.80;
        B[OPPOSTA[mossa]][s] = 0.20;
      }
    }
    return B;
  }

  const B = [SU, GIU, SINISTRA, DESTRA].map(matrice_B);

  // Il radar non è una mossa: il serpente prosegue dritto e scansiona
  function mossa_effettiva(a, direzione_attuale) {
    return a === RADAR ? direzione_attuale : a;
  }

  // q(s_{t+1} | a) = B_a q_t
  function prior_predittivo(q, a, direzione_attuale) {
    const M = B[mossa_effettiva(a, direzione_attuale)];
    const r = [];
    for (let i = 0; i < N_STATI; i++) {
      let v = 0;
      for (let j = 0; j < N_STATI; j++) v += M[i][j] * q[j];
      r.push(v);
    }
    return normalizza(r);
  }

  // Preferenze C: il serpente preferisce SENTIRE la mela davanti a sé
  const LOG_PREF_RELATIVA = { davanti: 0.0, lato: -1.5, dietro: -3.0 };

  function relazione(o, mossa) {
    if (o === mossa) return "davanti";
    if (o === OPPOSTA[mossa]) return "dietro";
    return "lato";
  }

  function log_pC(mossa) {
    const logits = [];
    for (let o = 0; o < N_STATI; o++) logits.push(LOG_PREF_RELATIVA[relazione(o, mossa)]);
    const lse = Math.log(somma(logits.map(Math.exp)));
    return logits.map((x) => x - lse); // normalizzata: è una log-probabilità
  }

  // score(s) = E_{o ~ p(o|s)}[ log pC(o) ], un valore per ogni stato s
  function score(mossa) {
    const lp = log_pC(mossa);
    const sc = [];
    for (let s = 0; s < N_STATI; s++) {
      let v = 0;
      for (let o = 0; o < N_STATI; o++) v += A_OLFATTO[o][s] * lp[o];
      sc.push(v);
    }
    return sc;
  }

  // VFE 
  // F = KL(q || prior) - E_q[log p(o|s)] = complexity - accuracy
  function vfe(q, prior, log_L) {
    const qc = q.map((x) => Math.max(x, EPS));
    const complexity = kl(qc, prior);
    const accuracy = somma(qc.map((x, s) => x * log_L[s]));
    return { vfe: complexity - accuracy, complexity, accuracy };
  }

  // EFE 

  // Generatore di numeri casuali con seme (in Python: np.random.default_rng(seme)).
  // Serve per usare gli stessi campioni per tutte le azioni.
  function rng_con_seme(seme) {
    let t = seme >>> 0;
    return () => {
      t += 0x6d2b79f5;
      let r = Math.imul(t ^ (t >>> 15), 1 | t);
      r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
      return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Estrae un indice secondo le probabilità p (in Python: rng.choice(N, p=p))
  function scegli(p, rnd) {
    let u = rnd();
    for (let i = 0; i < p.length; i++) {
      u -= p[i];
      if (u <= 0) return i;
    }
    return p.length - 1;
  }

  const colonna = (M, s) => M.map((riga) => riga[s]);

  // o ~ p(o|s): si estrae una direzione dalla colonna s della matrice A
  function campiona_osservazione(s, m, rnd) {
    const olfatto = scegli(colonna(A_OLFATTO, s), rnd);
    const radar = scegli(colonna(A_RADAR, s), rnd); // estratto sempre, campioni allineati tra azioni
    return { olfatto, radar: m === 1 ? radar : null, m };
  }

  // IG(a) = E_{o ~ q(o|a)} [ KL( q(s|o,a) || q(s|a) ) ] stimato con Monte Carlo
  function information_gain(q, a, direzione_attuale, rnd, n = N_MC) {
    const q_a = prior_predittivo(q, a, direzione_attuale);
    const m = a === RADAR ? 1 : 0;
    let tot = 0;
    for (let k = 0; k < n; k++) {
      const s = scegli(q_a, rnd);
      const o = campiona_osservazione(s, m, rnd);
      const ll = log_likelihood(o);
      const post = softmax(ll.map((v, i) => v + Math.log(q_a[i])));
      tot += kl(post, q_a);
    }
    return tot / n;
  }

  // PG(a) = E_{s ~ q(s|a)}[ score(s) ] - costo(a)
  function pragmatic_gain(q, a, direzione_attuale) {
    const q_a = prior_predittivo(q, a, direzione_attuale);
    const sc = score(mossa_effettiva(a, direzione_attuale));
    return somma(q_a.map((x, s) => x * sc[s])) - COSTO_EFE[a];
  }

  // EFE(a) = -IG(a) - PG(a);  pi(a) = softmax(-gamma * EFE(a));  a_t = argmax pi
  function seleziona_azione(q, direzione_attuale) {
    const seme = Math.floor(Math.random() * 2 ** 31); // stessi campioni per tutte le azioni
    const ig = AZIONI.map((a) => information_gain(q, a, direzione_attuale, rng_con_seme(seme)));
    const pg = AZIONI.map((a) => pragmatic_gain(q, a, direzione_attuale));
    const efe = AZIONI.map((_, i) => -ig[i] - pg[i]);
    const pi = softmax(efe.map((e) => -GAMMA * e));
    let a = 0;
    for (let i = 1; i < pi.length; i++) if (pi[i] > pi[a]) a = i;
    return { a: AZIONI[a], d: { ig, pg, efe, pi } };
  }

  // Prior iniziale: mela nuova, nessuna idea di dove sia
  const D = Array(N_STATI).fill(1 / N_STATI);

  return {
    STATI, N_STATI, SU, GIU, SINISTRA, DESTRA, AZIONI, NOMI_AZIONI, RADAR, EPS,
    A_OLFATTO, A_RADAR, COSTO_ENERGIA, OPPOSTA, D,
    normalizza, entropia, kl, softmax, log_likelihood, prior_predittivo,
    mossa_effettiva, vfe, seleziona_azione, scegli, colonna,
  };
})();
