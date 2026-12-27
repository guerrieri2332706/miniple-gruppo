# Grafico di confronto (Figura 1 del report): la loss di validazione dei cinque run sugli stessi assi.
# Legge i dati dalla repository e salva report_latex/figures/confronto_validazione.pdf.
# Si lancia dalla cartella principale miniple-gruppo:
#   python report_latex/figures/confronto_validazione.py
import json
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8})   # testo leggibile alla larghezza della pagina

# Il target: la loss finale del controllo del docente (baselines/3b/validation.json)
TARGET = 3.0082439556717873

# I cinque run: nome nella legenda, file delle metriche, colore, tipo di linea
# (linea continua = seed 1337, tratteggiata = seed 1338)
runs = [
    ("Control, seed 1337 (supplied)", "baselines/3b/metrics.jsonl", "tab:blue", "-"),
    ("Control, seed 1338", "results/runs/control_seed1338/metrics.jsonl", "tab:blue", "--"),
    ("PLE 80, seed 1337", "results/runs/candidate_ple80/metrics.jsonl", "tab:orange", "-"),
    ("PLE 80, seed 1338", "results/runs/candidate_ple80_seed1338/metrics.jsonl", "tab:orange", "--"),
    ("FFN 3504, seed 1337", "results/runs/ablation_ff3504/metrics.jsonl", "tab:green", "-"),
]

# Due riquadri: tutto il training a sinistra, lo zoom sulla fine a destra
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.4))

for name, path, color, style in runs:
    # Ogni riga del file e' una misura; teniamo solo quelle di validazione.
    # L'ablation e' stata interrotta e ripresa dall'update 7000: alcune validazioni
    # (update 7250, 7500, 7750) compaiono due volte. Per ogni update teniamo
    # l'ultima misura, cioe' quella del run ripreso.
    val = {}
    for line in open(path):
        r = json.loads(line)
        if r["event"] == "validation":
            val[r["step"]] = r
    val = [val[step] for step in sorted(val)]
    tokens = [r["tokens"] / 1e9 for r in val]   # token in miliardi
    loss = [r["loss"] for r in val]
    print(name, "- loss finale:", loss[-1])     # per controllare i numeri
    for ax in (ax1, ax2):
        ax.plot(tokens, loss, color=color, linestyle=style, label=name)

for ax in (ax1, ax2):
    ax.axvline(1.5, color="gray", linestyle=":")   # inizio del mix dei dati
    ax.axvline(2.1, color="gray", linestyle=":")   # inizio del cooldown
    ax.axhline(TARGET, color="black", linestyle="--", linewidth=0.8,
               label="Target 3.0082 (supplied control)")   # linea del target
    ax.set_xlabel("Training tokens (billions)")
    ax.grid(alpha=0.3)

ax1.set(title="Full run", ylabel="Validation cross-entropy", ylim=(2.95, 4.0))
ax2.set(title="Last 0.5B tokens", xlim=(2.5, 3.0), ylim=(2.99, 3.10))
ax1.legend(fontsize=6.5)

fig.savefig("report_latex/figures/confronto_validazione.pdf", bbox_inches="tight")
print("Salvato: report_latex/figures/confronto_validazione.pdf")
