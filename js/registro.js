// REGISTRO DELLE METRICHE E GRAFICI
// Salva a ogni passo le grandezze e disegna i grafici di confronto tra i due metodi e genera il CSV da scaricare.
// Tutto avviene nel browser senza nessun server.

const Registro = (() => {
  // Un elenco di righe per ogni metodo (una riga = un passo del gioco)
  const dati = { esplicita: [], ammortizzata: [] };

  const NOMI = { esplicita: "Inferenza esplicita", ammortizzata: "Inferenza ammortizzata" };
  const COLORI = { esplicita: "#00e5ff", ammortizzata: "#c77dff" };
  const FINESTRA = 50; // passi usati per la media mobile nei grafici

  let metodoAttivo = null;

  // Una nuova esecuzione cancella solo i dati del metodo che riparte
  function nuovaEsecuzione(metodo) {
    metodoAttivo = metodo;
    dati[metodo] = [];
    disegna();
  }

  function aggiungi(riga) {
    if (!metodoAttivo) return;
    const elenco = dati[metodoAttivo];
    const prec = elenco[elenco.length - 1];
    riga.passo = elenco.length + 1;
    riga.metodo = metodoAttivo;
    // contatori cumulativi: partita, mele e KO dall'inizio dell'esecuzione
    riga.mele_totali = (prec ? prec.mele_totali : 0) + (riga.evento === "mangiato" ? 1 : 0);
    riga.ko_totali = (prec ? prec.ko_totali : 0) + (riga.evento === "ko" ? 1 : 0);
    riga.partita = (prec ? prec.ko_totali : 0) + 1;
    elenco.push(riga);
    // i grafici si aggiornano ogni 25 passi, per non rallentare il gioco
    if (riga.passo % 25 === 0) disegna();
  }

  // CSV
  // Separatore ";" e virgola decimale: Excel in italiano lo apre già diviso in colonne
  function numero(v) {
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(6).replace(".", ",");
    return v === null || v === undefined ? "" : String(v);
  }

  function scaricaCSV() {
    const righe = [...dati.esplicita, ...dati.ammortizzata];
    if (righe.length === 0) {
      alert("Non ci sono ancora dati: fai partire almeno un agente.");
      return;
    }
    const colonne = Object.keys(righe[0]);
    const testo = [colonne.join(";")]
      .concat(righe.map((r) => colonne.map((c) => numero(r[c])).join(";")))
      .join("\n");
    const blob = new Blob(["﻿" + testo], { type: "text/csv;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "activegame_dati.csv";
    link.click();
    URL.revokeObjectURL(link.href);
  }

  function azzera() {
    dati.esplicita = [];
    dati.ammortizzata = [];
    disegna();
  }

  // Calcoli per i grafici
  function mediaMobile(valori) {
    const out = [];
    let somma = 0;
    for (let i = 0; i < valori.length; i++) {
      somma += valori[i];
      if (i >= FINESTRA) somma -= valori[i - FINESTRA];
      out.push(somma / Math.min(i + 1, FINESTRA));
    }
    return out;
  }

  const media = (v) => (v.length ? v.reduce((a, b) => a + b, 0) / v.length : NaN);

  // Grafico a linee in SVG, con una serie per metodo
  function grafico(idSvg, titolo, estrai, opzioni = {}) {
    const svg = document.getElementById(idSvg);
    if (!svg) return;
    const W = 520, H = 230, L = 46, R = 12, T = 30, B = 34;
    const serie = {};
    let maxX = 1, minY = Infinity, maxY = -Infinity;
    for (const m of Object.keys(dati)) {
      if (dati[m].length === 0) continue;
      let valori = dati[m].map(estrai);
      if (opzioni.media !== false) valori = mediaMobile(valori);
      serie[m] = valori;
      maxX = Math.max(maxX, valori.length);
      for (const v of valori) { minY = Math.min(minY, v); maxY = Math.max(maxY, v); }
    }
    if (opzioni.minY !== undefined) minY = opzioni.minY;
    if (opzioni.maxY !== undefined) maxY = opzioni.maxY;
    if (!isFinite(minY)) { minY = 0; maxY = 1; }
    if (maxY - minY < 1e-9) maxY = minY + 1;

    const X = (i) => L + (i / Math.max(maxX - 1, 1)) * (W - L - R);
    const Y = (v) => T + (1 - (v - minY) / (maxY - minY)) * (H - T - B);

    let s = `<text x="${L}" y="18" class="g-titolo">${titolo}</text>`;
    for (let k = 0; k <= 4; k++) {
      const v = minY + (k / 4) * (maxY - minY);
      s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="g-griglia"/>`;
      s += `<text x="${L - 6}" y="${Y(v) + 4}" class="g-asse" text-anchor="end">${opzioni.percento ? Math.round(v * 100) + "%" : maxY - minY > 10 ? Math.round(v) : +v.toFixed(2)}</text>`;
    }
    s += `<text x="${L}" y="${H - 8}" class="g-asse">0</text>`;
    s += `<text x="${W - R}" y="${H - 8}" class="g-asse" text-anchor="end">${maxX} passi</text>`;

    for (const m of Object.keys(serie)) {
      const v = serie[m];
      const passo = Math.max(1, Math.floor(v.length / 400)); // al massimo ~400 punti
      let d = "";
      for (let i = 0; i < v.length; i += passo) d += (d ? "L" : "M") + X(i).toFixed(1) + " " + Y(v[i]).toFixed(1);
      d += "L" + X(v.length - 1).toFixed(1) + " " + Y(v[v.length - 1]).toFixed(1);
      s += `<path d="${d}" fill="none" stroke="${COLORI[m]}" stroke-width="2"/>`;
    }
    if (Object.keys(serie).length === 0) {
      s += `<text x="${W / 2}" y="${H / 2}" class="g-asse" text-anchor="middle">Nessun dato: fai partire un agente</text>`;
    }
    svg.innerHTML = s;
  }

  // Tabella riassuntiva per metodo
  function tabella() {
    const el = document.getElementById("riepilogo");
    if (!el) return;
    const voci = [
      ["Passi", (r) => r.length],
      ["Mele mangiate", (r) => r[r.length - 1].mele_totali],
      ["Passi per mela", (r) => (r[r.length - 1].mele_totali ? (r.length / r[r.length - 1].mele_totali).toFixed(1) : "–")],
      ["KO", (r) => r[r.length - 1].ko_totali],
      ["Uso del radar", (r) => (100 * media(r.map((x) => (x.azione === "radar" ? 1 : 0)))).toFixed(1) + "%"],
      ["Credenza corretta", (r) => (100 * media(r.map((x) => x.credenza_corretta))).toFixed(1) + "%"],
      ["Entropia media", (r) => media(r.map((x) => x.entropia)).toFixed(3)],
      ["VFE media", (r) => media(r.map((x) => x.vfe)).toFixed(3)],
      ["Tempo di inferenza", (r) => media(r.map((x) => x.tempo_inferenza_ms)).toFixed(4) + " ms"],
    ];
    let h = `<table><thead><tr><th>Metrica</th>`;
    for (const m of Object.keys(dati)) h += `<th style="color:${COLORI[m]}">${NOMI[m]}</th>`;
    h += `</tr></thead><tbody>`;
    for (const [nome, f] of voci) {
      h += `<tr><td>${nome}</td>`;
      for (const m of Object.keys(dati)) h += `<td>${dati[m].length ? f(dati[m]) : "–"}</td>`;
      h += `</tr>`;
    }
    el.innerHTML = h + `</tbody></table>`;
  }

  function disegna() {
    grafico("gMele", "Mele mangiate (totale)", (r) => r.mele_totali, { media: false, minY: 0 });
    grafico("gCorretta", "Credenza corretta (media mobile)", (r) => r.credenza_corretta, { minY: 0, maxY: 1, percento: true });
    grafico("gEntropia", "Entropia H(q) (media mobile)", (r) => r.entropia, { minY: 0, maxY: Math.log(4) });
    grafico("gVfe", "VFE (media mobile)", (r) => r.vfe);
    grafico("gRadar", "Uso del radar (media mobile)", (r) => (r.azione === "radar" ? 1 : 0), { minY: 0, maxY: 1, percento: true });
    grafico("gProbRadar", "Probabilità del radar p(radar) (media mobile)", (r) => r.p_radar, { minY: 0, maxY: 1, percento: true });
    tabella();
  }

  return { nuovaEsecuzione, aggiungi, scaricaCSV, azzera, disegna };
})();
