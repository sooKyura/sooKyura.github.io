
// Traduzione in JavaScript di inferenzaEsplicita.py
// Metodo A: inferenza esplicita del posteriore (Bayes update) + EFE
// Filtro bayesiano discreto in due fasi:
//   1. predizione dinamica:    q⁻(s_t) = B_{mossa_{t-1}} q(s_{t-1})
//      (se la mela è nuova, invece, q⁻ = D: nessuna idea di dove sia)
//   2. correzione osservativa: q(s_t) = L(s_t) q⁻(s_t) / sum_s L(s) q⁻(s)

class AgenteBayes {
  constructor() {
    // Prior iniziale D: la mela può essere in qualunque direzione
    this.q = AI.D.slice();
  }

  aggiorna(o, mossa_prec, nuovo_inizio) {
    // predizione dinamica con la matrice della mossa eseguita, oppure, se la mela è nuova, si riparte dal prior D
    const prior = nuovo_inizio
      ? AI.D.slice()
      : AI.prior_predittivo(this.q, mossa_prec, mossa_prec);

    // likelihood con maschera sul radar
    const log_L = AI.log_likelihood(o);

   
    let q = AI.softmax(prior.map((p, s) => Math.log(Math.max(p, AI.EPS)) + log_L[s]));
    q = AI.normalizza(q);

    this.q = q;
    // si restituiscono prior, likelihood e belief per VFE/accuracy/complexity
    return { q, prior, log_L };
  }
}
