import csv
import numpy as np

# VARIABILI DI PROBLEMA

# Stato nascosto: dove si trova la mela rispetto alla testa
STATI = ["su", "giu", "sinistra", "destra"]
N_STATI = len(STATI)
SU, GIU, SINISTRA, DESTRA = 0, 1, 2, 3

# Azioni: 4 mosse (pragmatiche) + radar (epistemica)
AZIONI = [0, 1, 2, 3, 4]
NOMI_AZIONI = {0: "su", 1: "giu", 2: "sinistra", 3: "destra", 4: "radar"}
N_AZIONI = len(AZIONI)
RADAR = 4

EPS = 1e-12                 # clamp inferiore per likelihood e belief 

# Osservazioni
P_OLFATTO_GIUSTO = 0.55   # l'olfatto indica la direzione giusta il 55% delle volte
P_RADAR_GIUSTO = 0.95     # il radar quasi sempre

# Costi (uno per ogni azione)
COSTO_ENERGIA = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0}   # solo il radar costa
COSTO_EFE     = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.7}  # il radar "pesa" nella decisione

GAMMA = 16.0   # precisione della softmax sulle azioni 
N_MC = 64      # campioni Monte Carlo per stimare l'IG 

# FUNZIONI BASE

def normalizza(p):
    p = np.maximum(p, EPS)
    return p / p.sum()


def entropia(q):
    """H(q) = -sum q log q  (2.3.2)"""
    q = np.maximum(q, EPS)
    return float(-(q * np.log(q)).sum())


def kl(q, p):
    """KL(q || p)"""
    q = np.maximum(q, EPS)
    p = np.maximum(p, EPS)
    return float((q * (np.log(q) - np.log(p))).sum())


def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()

# MODELLO GENERATIVO DELL'AGENTE

# Likelihood p(o|s): matrici A 
# Le osservazioni sono categorie (una delle 4 direzioni), quindi usiamo una tabella:  A[o, s] = p(o | s)
# Ogni colonna somma a 1 (dato lo stato, le probabilità delle osservazioni)
def matrice_A(p_giusto):
    p_sbagliato = (1 - p_giusto) / (N_STATI - 1)
    A = np.full((N_STATI, N_STATI), p_sbagliato)
    np.fill_diagonal(A, p_giusto)
    return A


A_OLFATTO = matrice_A(P_OLFATTO_GIUSTO)   # sempre disponibile 
A_RADAR = matrice_A(P_RADAR_GIUSTO)       # solo dopo l'azione radar 


def log_likelihood(o):
    """
    Calcola log p(o|s) per ognuno dei 4 stati s.

    o = {"olfatto": 0-3, "radar": 0-3 oppure None, "m": 0 o 1}
      - olfatto: direzione indicata dall'olfatto (sempre presente)
      - radar:   direzione indicata dal radar (solo se attivato)
      - m:       maschera, vale 1 se in questo step c'è la lettura del radar

    log p(o|s) = log A_olfatto[olfatto, s] + m * log A_radar[radar, s]

    Le due osservazioni si sommano in log ossia si moltiplicano come
    probabilità. Se m = 0 il radar non contribuisce: si usa solo l'olfatto.
    Il risultato è limitato in basso a log(EPS) per evitare valori -infinito.
    """
    ll = np.log(A_OLFATTO[o["olfatto"], :])
    if o["m"] == 1:
        ll = ll + np.log(A_RADAR[o["radar"], :])
    return np.maximum(ll, np.log(EPS))


#  Matrici di transizione B: (B_a)[i, j] = p(s_{t+1} = i | s_t = j, a_t = a)
# Come cambia la direzione della mela dopo che la testa si sposta:
#  vado VERSO la mela: resta in quella direzione, finché non la raggiungo in linea e allora "scivola" di lato
#  vado di LATO: la mela tende a finire dalla parte opposta alla mossa
#  vado nella direzione OPPOSTA: la mela resta dov'è

OPPOSTA = {SU: GIU, GIU: SU, SINISTRA: DESTRA, DESTRA: SINISTRA}
LATI = {SU: [SINISTRA, DESTRA], GIU: [SINISTRA, DESTRA],
        SINISTRA: [SU, GIU], DESTRA: [SU, GIU]}


def matrice_B(mossa):
    B = np.zeros((N_STATI, N_STATI))
    for s in range(N_STATI):           # s = colonna = stato di partenza
        if s == mossa:                 # vado verso la mela
            B[s, s] = 0.85
            for lato in LATI[mossa]:
                B[lato, s] = 0.075
        elif s == OPPOSTA[mossa]:      # mi allontano: resta dietro
            B[s, s] = 1.0
        else:                          # la mela è di lato
            B[s, s] = 0.80
            B[OPPOSTA[mossa], s] = 0.20
    return B


B = {m: matrice_B(m) for m in (SU, GIU, SINISTRA, DESTRA)}
for _m, _M in B.items():
    assert np.allclose(_M.sum(axis=0), 1.0), f"B_{_m} non è colonna-stocastica"


def mossa_effettiva(a, direzione_attuale):
    """Il radar non è una mossa: il serpente prosegue dritto e scansiona"""
    return direzione_attuale if a == RADAR else a


def prior_predittivo(q, a, direzione_attuale):
    """q(s_{t+1} | a) = B_a q_t"""
    return normalizza(B[mossa_effettiva(a, direzione_attuale)] @ q)


# Preferenze C e score(s) 
# Il serpente preferisce SENTIRE la mela davanti a sé, cioè nella direzione in cui sta andando. log pC(o) per l'osservazione o:
LOG_PREF_RELATIVA = {"davanti": 0.0, "lato": -1.5, "dietro": -3.0}


def relazione(o, mossa):
    if o == mossa:
        return "davanti"
    if o == OPPOSTA[mossa]:
        return "dietro"
    return "lato"


def log_pC(mossa):
    """Distribuzione preferita sulle osservazioni, data la direzione di marcia"""
    logits = np.array([LOG_PREF_RELATIVA[relazione(o, mossa)] for o in range(N_STATI)])
    return logits - np.log(np.exp(logits).sum())   # normalizzata: è una log-probabilità


def score(mossa):
    """
    score(s) = E_{o ~ p(o|s)}[ log pC(o) ]  
    Valore atteso della log-preferenza sotto le osservazioni che lo stato s genererebbe (olfatto che sempre presente).
    Restituisce un vettore: un valore per ogni stato s.
    """
    return A_OLFATTO.T @ log_pC(mossa)

# VFE

def vfe(q, prior, log_L):
    """
    F = sum q [log q - log p(o|s) - log p(s)] = KL(q || prior)  -  E_q[log p(o|s)] = complexity      -  accuracy
    """
    q = np.maximum(q, EPS)
    complexity = kl(q, prior)
    accuracy = float((q * log_L).sum())
    return {"vfe": complexity - accuracy, "complexity": complexity, "accuracy": accuracy}

# EFE

def campiona_osservazione(s, m, rng):
    """
    o ~ p(o|s) del modello generativo: si estrae una direzione dalla colonna s della matrice A. Il radar solo se m = 1.
    """
    olfatto = rng.choice(N_STATI, p=A_OLFATTO[:, s])
    radar = rng.choice(N_STATI, p=A_RADAR[:, s])   # estratto sempre, così i campioni restano allineati tra azioni
    return {"olfatto": olfatto, "radar": radar if m == 1 else None, "m": m}


def information_gain(q, a, direzione_attuale, rng, n=N_MC):
    """
    IG(a) = E_{o ~ q(o|a)} [ KL( q(s|o,a) || q(s|a) ) ]  stimato con Monte Carlo:
      - s ~ q(s_{t+1} | a)
      - o ~ p(o|s), con il radar disponibile solo se a = RADAR
      - q(s|o,a) ∝ p(o|s) q(s|a)
      - KL e media sugli n campioni
    """
    q_a = prior_predittivo(q, a, direzione_attuale)
    m = 1 if a == RADAR else 0
    tot = 0.0
    for _ in range(n):
        s = rng.choice(N_STATI, p=q_a)
        o = campiona_osservazione(s, m, rng)
        log_post = log_likelihood(o) + np.log(q_a)
        post = softmax(log_post)
        tot += kl(post, q_a)
    return tot / n


def pragmatic_gain(q, a, direzione_attuale):
    """PG(a) = E_{s ~ q(s|a)}[ score(s) ] - costo(a)"""
    q_a = prior_predittivo(q, a, direzione_attuale)
    mossa = mossa_effettiva(a, direzione_attuale)
    return float(q_a @ score(mossa)) - COSTO_EFE[a]


def seleziona_azione(q, direzione_attuale, rng):
    """
    EFE(a) = -IG(a) - PG(a)
    pi(a)  = softmax(-gamma * EFE(a))
    a_t    = argmax_a pi(a)
    """
    # Stessi campioni casuali per tutte le azioni:
    # le azioni vengono confrontate sugli stessi scenari simulati, così la differenza di IG non è coperta dal rumore della stima Monte Carlo.
    seme = int(rng.integers(1 << 31))
    ig = np.array([information_gain(q, a, direzione_attuale, np.random.default_rng(seme)) for a in AZIONI])
    pg = np.array([pragmatic_gain(q, a, direzione_attuale) for a in AZIONI])
    efe = -ig - pg
    pi = softmax(-GAMMA * efe)
    a = AZIONI[int(np.argmax(pi))]
    return a, {"ig": ig, "pg": pg, "efe": efe, "pi": pi}

# MONDO: il gioco Snake (processo generativo + attuatore + energia)
# griglia 15x15, bordi passanti, mela, ostacoli che cambiano e aumentano a ogni mela, KO.

COLS, ROWS = 15, 15
START_OBSTACLES = 3
OBSTACLES_PER_FOOD = 1
MAX_OBSTACLES = 20
ENERGIA_INIZIALE = 20.0
ENERGIA_PER_MELA = 5.0          # mangiare ricarica l'energia
PASSI = {SU: (0, -1), GIU: (0, 1), SINISTRA: (-1, 0), DESTRA: (1, 0)}


class Mondo:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.partite = 0
        self.record = 0
        self.nuova_partita()

    # preparazione 
    def nuova_partita(self):
        self.serpente = [(7, 7), (6, 7), (5, 7)]   # (7, 7) e la testa 
        self.direzione = DESTRA
        self.punteggio = 0
        self.mele_mangiate = 0
        self.energia = ENERGIA_INIZIALE
        self.radar_attivo = False                  # one-shot
        self.ostacoli = []
        self.mela = None
        self.ostacoli = self._piazza_ostacoli()
        self.mela = self._cella_libera()
        self.partite += 1

    def _cella_libera(self):
        hx, hy = self.serpente[0]
        while True:
            c = (int(self.rng.integers(COLS)), int(self.rng.integers(ROWS)))
            vicino = abs(c[0] - hx) + abs(c[1] - hy) <= 3
            if c not in self.serpente and c not in self.ostacoli and c != self.mela and not vicino:
                return c

    def _piazza_ostacoli(self):
        n = min(START_OBSTACLES + self.mele_mangiate * OBSTACLES_PER_FOOD, MAX_OBSTACLES)
        self.ostacoli = []
        for _ in range(n):
            self.ostacoli.append(self._cella_libera())
        return self.ostacoli

    # stato nascosto 
    def stato(self):
        """
        Lo stato vero s: dove si trova la mela rispetto alla testa.
        Con i bordi passanti si usa la distanza più corta.
        Vince l'asse con la distanza maggiore.
        """
        hx, hy = self.serpente[0]
        dx = (self.mela[0] - hx + COLS // 2) % COLS - COLS // 2
        dy = (self.mela[1] - hy + ROWS // 2) % ROWS - ROWS // 2
        if abs(dx) >= abs(dy):
            return DESTRA if dx > 0 else SINISTRA
        return GIU if dy > 0 else SU

    # modulo sensoriale 
    def osserva(self):
        """o_t = [olfatto] oppure [olfatto, radar]"""
        s = self.stato()
        olfatto = int(self.rng.choice(N_STATI, p=A_OLFATTO[:, s]))
        if self.radar_attivo:
            radar = int(self.rng.choice(N_STATI, p=A_RADAR[:, s]))
            self.radar_attivo = False               # one-shot
            return {"olfatto": olfatto, "radar": radar, "m": 1}
        return {"olfatto": olfatto, "radar": None, "m": 0}

    # vincoli fisici post-decisione 
    def _cella_dopo(self, mossa):
        hx, hy = self.serpente[0]
        px, py = PASSI[mossa]
        return ((hx + px) % COLS, (hy + py) % ROWS)

    def _sicura(self, mossa):
        if mossa == OPPOSTA[self.direzione]:
            return False                            # niente inversione a U
        c = self._cella_dopo(mossa)
        return c not in self.ostacoli and c not in self.serpente[:-1]

    def vincoli(self, a, preferenze):
        """
        Il metodo decide, il mondo applica i limiti fisici DOPO la decisione.
          - radar senza energia -> si prosegue dritto senza radar
          - mossa contro ostacolo/corpo -> la prossima azione preferita dall'agente (in ordine di pi) che sia possibile
        Restituisce (azione eseguita, override sì/no).
        """
        if a == RADAR and self.energia < COSTO_ENERGIA[RADAR]:
            a = self.direzione
        if self._sicura(mossa_effettiva(a, self.direzione)):
            return a, a != preferenze[0]
        for alt in preferenze:
            if alt == RADAR and self.energia < COSTO_ENERGIA[RADAR]:
                continue
            if self._sicura(mossa_effettiva(alt, self.direzione)):
                return alt, True
        return a, True                              # nessuna via d'uscita: KO

    # attuatore 
    def applica(self, a):
        """
        Applica l'azione e fa evolvere il mondo di uno step.
        Restituisce l'evento: None, "mangiato" o "ko".
        """
        self.energia -= COSTO_ENERGIA[a]
        if a == RADAR:
            self.radar_attivo = True
        mossa = mossa_effettiva(a, self.direzione)
        self.direzione = mossa

        testa = self._cella_dopo(mossa)
        if testa in self.ostacoli or testa in self.serpente[:-1]:
            self.record = max(self.record, self.punteggio)
            self.nuova_partita()
            return "ko"

        self.serpente.insert(0, testa)
        if testa == self.mela:
            self.punteggio += 1
            self.mele_mangiate += 1
            self.energia += ENERGIA_PER_MELA
            self._piazza_ostacoli()
            self.mela = self._cella_libera()
            return "mangiato"
        self.serpente.pop()
        return None

# CICLO DI INTERAZIONE

D = np.ones(N_STATI) / N_STATI   # prior iniziale: mela nuova, nessuna idea di dove sia

def esegui_episodio(agente, T=1000, seed=0, wandb_run=None):
    """
    Per ogni step:
      - il mondo produce o_t (olfatto, e radar se era stato attivato)
      - l'agente aggiorna q(s_t)       <- QUI differiscono i due metodi
      - l'agente sceglie a_t con EFE   <- uguale per entrambi
      - i vincoli fisici e l'attuatore applicano a_t
    L'agente deve avere il metodo:
      aggiorna(o, mossa_prec, nuovo_inizio, stato_vero) -> (q, prior, log_L)
    - mossa_prec:   la mossa fatta allo step prima (serve per B)
    - nuovo_inizio: True se la mela è nuova (mangiata o KO): il prior torna D
    - stato_vero:   serve SOLO al Metodo B come etichetta di training 
    """
    mondo = Mondo(seed)
    rng = np.random.default_rng(seed + 1)
    mossa_prec = mondo.direzione
    nuovo_inizio = True
    log = []

    for t in range(T):
        stato_vero = mondo.stato()
        o = mondo.osserva()

        q, prior, log_L = agente.aggiorna(o, mossa_prec, nuovo_inizio, stato_vero)
        f = vfe(q, prior, log_L)   # per il Metodo B è solo monitoraggio diagnostico 

        a_scelta, d = seleziona_azione(q, mondo.direzione, rng)
        preferenze = [AZIONI[i] for i in np.argsort(-d["pi"])]   # azioni in ordine di pi
        a, override = mondo.vincoli(a_scelta, preferenze)

        mossa_prec = mossa_effettiva(a, mondo.direzione)
        partita = mondo.partite
        evento = mondo.applica(a)
        nuovo_inizio = evento is not None

        riga = {
            "t": t,
            "partita": partita,
            "stato_vero": STATI[stato_vero],
            "olfatto": STATI[o["olfatto"]],
            "radar": STATI[o["radar"]] if o["m"] else "",
            "m": o["m"],
            "q_su": q[SU], "q_giu": q[GIU], "q_sinistra": q[SINISTRA], "q_destra": q[DESTRA],
            "entropia": entropia(q),
            "vfe": f["vfe"], "accuracy": f["accuracy"], "complexity": f["complexity"],
            "azione_scelta": NOMI_AZIONI[a_scelta],
            "azione": NOMI_AZIONI[a], "override": int(override),
            **{f"efe_{NOMI_AZIONI[x]}": d["efe"][i] for i, x in enumerate(AZIONI)},
            **{f"p_{NOMI_AZIONI[x]}": d["pi"][i] for i, x in enumerate(AZIONI)},
            "evento": evento or "",
            "punteggio": mondo.punteggio,
            "energia": mondo.energia,
        }
        riga.update(agente.diagnostica())
        log.append(riga)
        if wandb_run is not None:
            wandb_run.log(riga)

    return log


def salva_csv(log, percorso):
    with open(percorso, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        w.writeheader()
        w.writerows(log)


def riassunto(log, nome):
    n = len(log)
    corretti = sum(
        1 for r in log
        if STATI[int(np.argmax([r["q_su"], r["q_giu"], r["q_sinistra"], r["q_destra"]]))] == r["stato_vero"]
    )
    mele = sum(1 for r in log if r["evento"] == "mangiato")
    ko = sum(1 for r in log if r["evento"] == "ko")
    radar = sum(1 for r in log if r["azione"] == "radar")
    punteggi = {}
    for r in log:
        punteggi[r["partita"]] = max(punteggi.get(r["partita"], 0), r["punteggio"])
    print(f"\n=== {nome} ===")
    print(f"step: {n}   mele mangiate: {mele}   KO: {ko}   record: {max(punteggi.values())}")
    print(f"passi medi per mela: {n / max(mele, 1):.1f}")
    print(f"radar usato: {radar} volte ({100 * radar / n:.1f}% degli step)")
    print(f"direzione più probabile = direzione vera: {100 * corretti / n:.1f}% degli step")
    print(f"VFE media: {np.mean([r['vfe'] for r in log]):.3f}   entropia media: {np.mean([r['entropia'] for r in log]):.3f}")


def grafici(log, percorso, titolo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["t"] for r in log]
    fig, ax = plt.subplots(6, 1, figsize=(12, 15), sharex=True)

    # stato vero e osservazioni
    y = {nome: i for i, nome in enumerate(STATI)}
    ax[0].plot(t, [y[r["stato_vero"]] for r in log], lw=1.2, c="black", label="stato vero")
    ax[0].scatter(t, [y[r["olfatto"]] for r in log], s=4, alpha=0.4, label="olfatto")
    tr = [r["t"] for r in log if r["m"]]
    ax[0].scatter(tr, [y[r["radar"]] for r in log if r["m"]], s=14, c="tab:red", label="radar")
    ax[0].set_yticks(range(N_STATI), STATI)
    ax[0].set_title("Direzione della mela e osservazioni")
    ax[0].legend(loc="upper right")

    # belief
    for k, nome in zip(["q_su", "q_giu", "q_sinistra", "q_destra"], STATI):
        ax[1].plot(t, [r[k] for r in log], lw=0.9, label=f"q({nome})")
    ax[1].set_title("Belief q(s_t)")
    ax[1].legend(loc="upper right")

    # VFE e decomposizione
    ax[2].plot(t, [r["vfe"] for r in log], lw=0.8)
    ax[2].set_title("VFE")
    ax[3].plot(t, [r["accuracy"] for r in log], lw=0.8, label="accuracy")
    ax[3].plot(t, [r["complexity"] for r in log], lw=0.8, label="complexity")
    ax[3].set_title("Decomposizione VFE")
    ax[3].legend(loc="upper right")

    # entropia
    ax[4].plot(t, [r["entropia"] for r in log], lw=0.8)
    ax[4].set_title("Entropia H(q)")

    # probabilità del radar e punteggio
    ax[5].plot(t, [r["p_radar"] for r in log], lw=0.8, c="tab:red", label="p(radar)")
    ax5b = ax[5].twinx()
    ax5b.plot(t, [r["punteggio"] for r in log], lw=1.0, c="tab:green", label="punteggio")
    ax[5].set_title("Probabilità dell'azione epistemica (radar) e punteggio")
    ax[5].legend(loc="upper left")
    ax5b.legend(loc="upper right")
    ax[5].set_xlabel("step")

    # linee verticali: mela mangiata (verde) e KO (rosso)
    for r in log:
        if r["evento"]:
            c = "tab:green" if r["evento"] == "mangiato" else "tab:red"
            for i in range(1, 5):
                ax[i].axvline(r["t"], color=c, alpha=0.25, lw=0.8)

    fig.suptitle(titolo)
    fig.tight_layout()
    fig.savefig(percorso, dpi=110)
    plt.close(fig)


def apri_wandb(nome):
    """W&B opzionale: se il pacchetto non c'è, si salva solo il CSV."""
    try:
        import wandb
        return wandb.init(project="active-inference-snake", name=nome)
    except Exception:
        return None
