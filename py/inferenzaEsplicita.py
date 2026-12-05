"""
Metodo Inferenza esplicita del posteriore (Bayes update) + EFE
Filtro bayesiano discreto in due fasi:
  1. predizione dinamica:    q⁻(s_t) = B_{mossa_{t-1}} q(s_{t-1}) (se la mela è nuova, invece, q⁻ = D: nessuna idea di dove sia)
  2. correzione osservativa: q(s_t)  = L(s_t) q⁻(s_t) / sum_s L(s) q⁻(s)
"""

import argparse
import time
import numpy as np

import activeInference as ai


class AgenteBayes:
    def __init__(self):
        # Prior iniziale D: la mela può essere in qualunque direzione
        self.q = ai.D.copy()
        self.ultimo_tempo = 0.0

    def aggiorna(self, o, mossa_prec, nuovo_inizio, stato_vero=None):
        # stato_vero non viene usato: l'agente non sa dove sia la mela
        t0 = time.perf_counter()

        # predizione dinamica con la matrice della mossa eseguita oppure, se la mela è nuova, si riparte dal prior D
        if nuovo_inizio:
            prior = ai.D.copy()
        else:
            prior = ai.prior_predittivo(self.q, mossa_prec, mossa_prec)

        # likelihood con maschera sul radar
        log_L = ai.log_likelihood(o)

        # correzione con Bayes: prodotto prior x likelihood e normalizzazione q(s) ∝ L(s) · q⁻(s)
        # si moltiplica la previsione (prior) per quanto l'osservazione è compatibile con ogni stato (likelihood), poi si normalizza perché le probabilità sommino a 1;
        # il prodotto si fa con i logaritmi (log prior + log L) per evitare che numeri molto piccoli diventino 0 per errore di arrotondamento;
        # la softmax riporta dai log alle probabilità e normalizza;
        # infine normalizza() alza a EPS i valori quasi nulli: una credenza a 0 esatto non potrebbe più cambiare e darebbe log(0) = -infinito.
        q = ai.softmax(np.log(np.maximum(prior, ai.EPS)) + log_L)
        q = ai.normalizza(q)

        self.q = q
        self.ultimo_tempo = time.perf_counter() - t0
        # si salvano prior predittivo, likelihood e belief per VFE/accuracy/complexity
        return q, prior, log_L

    def diagnostica(self):
        return {"tempo_inferenza_ms": 1000 * self.ultimo_tempo}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Snake - Metodo A: inferenza esplicita + EFE")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true", help="registra le metriche su W&B")
    args = p.parse_args()

    run = ai.apri_wandb("snake_metodo_A_bayes") if args.wandb else None
    log = ai.esegui_episodio(AgenteBayes(), T=args.steps, seed=args.seed, wandb_run=run)

    ai.riassunto(log, "Snake - Metodo A - Inferenza esplicita + EFE")
    print(f"tempo medio di inferenza: {np.mean([r['tempo_inferenza_ms'] for r in log]):.4f} ms/step")
    ai.salva_csv(log, "snake_metodo_a_log.csv")
    ai.grafici(log, "snake_metodo_a_grafici.png", "Snake — Metodo A: inferenza esplicita (Bayes) + EFE")
    print("salvati: snake_metodo_a_log.csv, snake_metodo_a_grafici.png")
    if run is not None:
        run.finish()
