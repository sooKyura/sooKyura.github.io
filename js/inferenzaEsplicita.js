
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

    // correzione con Bayes: prodotto prior x likelihood e normalizzazione q(s) ∝ L(s) · q⁻(s)
    // si moltiplica la previsione (prior) per quanto l'osservazione è compatibile con ogni stato (likelihood), poi si normalizza perché le probabilità sommino a 1;
    // il prodotto si fa con i logaritmi (log prior + log L) per evitare che numeri molto piccoli diventino 0 per errore di arrotondamento;
    // la softmax riporta dai log alle probabilità e normalizza;
    let q = AI.softmax(prior.map((p, s) => Math.log(Math.max(p, AI.EPS)) + log_L[s]));
    q = AI.normalizza(q);

    this.q = q;
    // si restituiscono prior, likelihood e belief per VFE/accuracy/complexity
    return { q, prior, log_L };
  }
}
