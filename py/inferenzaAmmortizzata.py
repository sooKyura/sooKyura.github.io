"""
Metodo Inferenza ammortizzata con PosteriorNet + EFE

Una rete neurale stima direttamente il belief:
q_theta(s_t | o_t, a_{t-1}) = softmax(f_theta(x_t))
con una sola forward-pass, al posto dell'aggiornamento bayesiano.

Addestramento online e supervisionato:
  - campioni (x_t, stato di riferimento) in un replay buffer a capacità finita
  - mini-batch casuali dal buffer
  - loss di cross-entropy  L(theta) = -log q_theta(s* | x_t)
  
Lo stato vero (dove si trova davvero la mela) è usato SOLO come etichetta di training, mai per decidere.

"""

import argparse
import time
import numpy as np

import activeInference as ai



# Feature design
# x_t = [ one-hot(olfatto), one-hot(radar) (tutti 0 se assente), m_t, one-hot(mossa_{t-1}) ]

def one_hot(i, n):
    v = [0.0] * n
    if i is not None:
        v[i] = 1.0
    return v


def feature(o, mossa_prec):
    olfatto = one_hot(o["olfatto"], ai.N_STATI)                            # direzione indicata dall'olfatto
    radar = one_hot(o["radar"] if o["m"] == 1 else None, ai.N_STATI)       # 0 se il radar non ha letto
    m = [float(o["m"])]                                                    # maschera del radar
    mossa = one_hot(mossa_prec, 4)                                         # mossa precedente
    return np.array(olfatto + radar + m + mossa)


N_FEATURE = ai.N_STATI + ai.N_STATI + 1 + 4



# La rete: MLP a un livello nascosto, softmax sui 4 stati
class PosteriorNet:
    def __init__(self, n_in=N_FEATURE, n_hid=32, n_out=ai.N_STATI, lr=3e-3, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": rng.normal(0, np.sqrt(2 / n_in), (n_hid, n_in)),
            "b1": np.zeros(n_hid),
            "W2": rng.normal(0, np.sqrt(1 / n_hid), (n_out, n_hid)),
            "b2": np.zeros(n_out),
        }
        # stato dell'ottimizzatore Adam (stessa forma dei parametri, tutto a 0)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.lr = lr

    def forward(self, X):
        """Forward: la rete guarda cosa sente il serpente (X) e dice subito
        dove pensa che sia la mela (q), senza usare Bayes.
        X: (batch, n_in) -> probabilità q (batch, 4) e livello nascosto h"""
        h = np.tanh(X @ self.p["W1"].T + self.p["b1"])
        z = h @ self.p["W2"].T + self.p["b2"]
        z = z - z.max(axis=1, keepdims=True)
        q = np.exp(z)
        q /= q.sum(axis=1, keepdims=True)
        return q, h

    def train_step(self, X, y):
        """Un passo di discesa del gradiente sulla cross-entropy media del mini-batch"""
        n = len(y)
        q, h = self.forward(X)
        loss = -np.mean(np.log(np.maximum(q[np.arange(n), y], ai.EPS)))

        # softmax + cross-entropy: dL/dz = q - onehot(y)
        dz = q.copy()
        dz[np.arange(n), y] -= 1
        dz /= n
        g = {
            "W2": dz.T @ h,
            "b2": dz.sum(axis=0),
        }
        dh = (dz @ self.p["W2"]) * (1 - h ** 2)
        g["W1"] = dh.T @ X
        g["b1"] = dh.sum(axis=0)

        # Adam
        self.t += 1
        beta1, beta2 = 0.9, 0.999
        for k in self.p:
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g[k]
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * g[k] ** 2
            mh = self.m[k] / (1 - beta1 ** self.t)
            vh = self.v[k] / (1 - beta2 ** self.t)
            self.p[k] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
        return float(loss)



# Replay buffer a capacità finita 
class ReplayBuffer:
    def __init__(self, capacita=2000, seed=0):
        self.X = []
        self.y = []
        self.capacita = capacita
        self.rng = np.random.default_rng(seed)

    def aggiungi(self, x, y):
        self.X.append(x)
        self.y.append(y)
        if len(self.y) > self.capacita:   # i campioni più vecchi vengono cancellati
            self.X.pop(0)
            self.y.pop(0)

    def campiona(self, n):
        idx = self.rng.integers(0, len(self.y), size=n)
        return np.array([self.X[i] for i in idx]), np.array([self.y[i] for i in idx])

    def __len__(self):
        return len(self.y)


# Agente con inferenza ammortizzata
class AgentePosteriorNet:
    def __init__(self, seed=0, batch=32, aggiornamenti_per_step=1):
        self.net = PosteriorNet(seed=seed)
        self.buffer = ReplayBuffer(seed=seed)
        self.batch = batch
        self.aggiornamenti = aggiornamenti_per_step
        self.q = ai.D.copy()            # ultima credenza (parte da 25% per direzione)
        self.ultima_loss = np.nan
        self.passi_training = 0
        self.ultimo_tempo = 0.0

    def aggiorna(self, o, mossa_prec, nuovo_inizio, stato_vero):
        x = feature(o, mossa_prec)

        # inferenza ammortizzata: UNA forward-pass 
        t0 = time.perf_counter()
        q, _ = self.net.forward(x[None, :])
        q = ai.normalizza(q[0])
        self.ultimo_tempo = time.perf_counter() - t0

        # training online supervisionato 
        # Etichetta: la direzione vera della mela quando è stata generata o_t.
        # Serve solo per il training, mai per decidere.
        self.buffer.aggiungi(x, stato_vero)
        if len(self.buffer) >= self.batch:
            for _ in range(self.aggiornamenti):
                Xb, yb = self.buffer.campiona(self.batch)
                self.ultima_loss = self.net.train_step(Xb, yb)
                self.passi_training += 1

        # monitoraggio diagnostico 
        # prior e likelihood servono SOLO per calcolare la VFE confrontabile
        # con il Metodo A: la rete non li usa per stimare q.
        if nuovo_inizio:
            prior = ai.D.copy()
        else:
            prior = ai.prior_predittivo(self.q, mossa_prec, mossa_prec)
        log_L = ai.log_likelihood(o)
        self.q = q
        return q, prior, log_L

    def diagnostica(self):
        return {"tempo_inferenza_ms": 1000 * self.ultimo_tempo, "loss_ce": self.ultima_loss}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Snake - Metodo B: PosteriorNet + EFE")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true", help="registra le metriche su W&B")
    args = p.parse_args()

    run = ai.apri_wandb("snake_metodo_B_posteriornet") if args.wandb else None
    log = ai.esegui_episodio(AgentePosteriorNet(seed=args.seed), T=args.steps, seed=args.seed, wandb_run=run)

    ai.riassunto(log, "Snake - Metodo B - PosteriorNet + EFE")
    print(f"tempo medio di inferenza (forward-pass): {np.mean([r['tempo_inferenza_ms'] for r in log]):.4f} ms/step")
    meta = len(log) // 2
    print(f"entropia media 1a metà: {np.mean([r['entropia'] for r in log[:meta]]):.3f}   "
          f"2a metà: {np.mean([r['entropia'] for r in log[meta:]]):.3f}")
    ai.salva_csv(log, "snake_metodo_b_log.csv")
    ai.grafici(log, "snake_metodo_b_grafici.png", "Snake — Metodo B: PosteriorNet (inferenza ammortizzata) + EFE")
    print("salvati: snake_metodo_b_log.csv, snake_metodo_b_grafici.png")
    if run is not None:
        run.finish()

