"""Controlli pre-pilota su CPU per l'esperimento PLE (track A, MiniPLE Challenge).

Non usa la GPU, non scarica dati e non modifica nessun file del progetto.
Uso, dalla cartella principale del repository (quella che contiene model.py):

    python pilota_cpu.py

Lo script controlla cinque cose:
  1. numero di parametri di controllo, candidato (ple_dim 80) e ablation (d_ff 3504);
  2. che il modello candidato a grandezza reale faccia un passo avanti e indietro;
  3. che il modello non "sbirci" i token futuri (causalita');
  4. che il modello si salvi e si ricarichi senza perdere niente;
  5. che una versione ridotta del modello impari davvero (la loss scende).
"""

import argparse
import io
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--repo", default=".", help="cartella del repository con model.py")
parser.add_argument("--steps", type=int, default=40, help="passi del mini-addestramento")
args = parser.parse_args()
sys.path.insert(0, str(Path(args.repo).resolve()))

import torch  # noqa: E402
from model import MiniPLE, MiniPLEConfig  # noqa: E402

MIN_PARAMS, MAX_PARAMS = 131_846_415, 161_145_617
ESPERIMENTI = {
    # nome: (modifiche alla configurazione, parametri attesi)
    "controllo (ple_dim 64)": (dict(ple_dim=64, d_ff=3072), 146_496_016),
    "candidato (ple_dim 80)": (dict(ple_dim=80, d_ff=3072), 156_486_448),
    "ablation (d_ff 3504)": (dict(ple_dim=64, d_ff=3504), 156_449_296),
}
CPU = dict(attn_backend="sdpa", loss_backend="chunked")  # percorsi che funzionano senza GPU
errori = []


def esito(ok: bool, messaggio: str) -> None:
    print(("  OK      " if ok else "  ERRORE  ") + messaggio)
    if not ok:
        errori.append(messaggio)


print(f"PyTorch {torch.__version__} | GPU disponibile: {torch.cuda.is_available()}")
print(f"Valore attuale di ple_dim in model.py: {MiniPLEConfig().ple_dim}\n")

# 1. Conteggio dei parametri (su dispositivo 'meta': non occupa memoria).
print("1. Numero di parametri")
for nome, (modifiche, attesi) in ESPERIMENTI.items():
    with torch.device("meta"):
        modello = MiniPLE(MiniPLEConfig(**modifiche, **CPU))
    totali = sum(p.numel() for p in modello.parameters())
    nella_fascia = MIN_PARAMS <= totali <= MAX_PARAMS
    esito(totali == attesi and nella_fascia,
          f"{nome}: {totali:,} parametri (attesi {attesi:,}; fascia ammessa: {'si' if nella_fascia else 'NO'})")

# 2. Un passo avanti e indietro del candidato a grandezza reale, su una sequenza corta.
print("\n2. Passo avanti e indietro del candidato a grandezza reale")
torch.manual_seed(1337)
cfg_candidato = MiniPLEConfig(ple_dim=80, d_ff=3072, **CPU)
candidato = MiniPLE(cfg_candidato)
x = torch.randint(0, cfg_candidato.vocab_size, (1, 65))
inizio = time.time()
loss = candidato(x[:, :-1], x[:, 1:])
loss.backward()
durata = time.time() - inizio
gradienti_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in candidato.parameters() if p.requires_grad)
uniforme = math.log(cfg_candidato.vocab_size)
esito(torch.isfinite(loss).item() and abs(loss.item() - uniforme) < 1.0,
      f"loss iniziale {loss.item():.3f} (un modello non allenato deve stare vicino a ln(32768) = {uniforme:.3f})")
esito(gradienti_ok, f"gradienti calcolati e finiti per tutti i parametri ({durata:.1f} s su CPU)")

# 3. Causalita': cambiare i token futuri non deve cambiare le uscite passate.
print("\n3. Il modello non guarda i token futuri")
with torch.no_grad():
    for p in candidato.parameters():  # pesi casuali ovunque, cosi' ogni parte del modello partecipa
        p.normal_(0.0, 0.02)
    candidato.eval()
    a = torch.randint(0, cfg_candidato.vocab_size, (1, 64))
    b = a.clone()
    b[:, 40:] = torch.randint(0, cfg_candidato.vocab_size, (1, 24))
    ha, hb = candidato._decoder(a), candidato._decoder(b)
    diff_passato = (ha[:, :40] - hb[:, :40]).abs().max().item()
    diff_futuro = (ha[:, 40:] - hb[:, 40:]).abs().max().item()
esito(diff_passato < 1e-5 and diff_futuro > 1e-3,
      f"posizioni 0-39 invariate (differenza {diff_passato:.1e}), posizioni 40-63 cambiate ({diff_futuro:.1e})")

# 4. Salvataggio e ricaricamento, nello stesso formato usato da train.py ed evaluate_loss.py.
print("\n4. Salvataggio e ricaricamento")
buffer = io.BytesIO()
torch.save({"model_config": asdict(cfg_candidato), "model": candidato.state_dict()}, buffer)
buffer.seek(0)
salvato = torch.load(buffer, weights_only=False)
ricaricato = MiniPLE(MiniPLEConfig.from_checkpoint(salvato["model_config"]))
ricaricato.load_state_dict(salvato["model"])
ricaricato.eval()
with torch.no_grad():
    uguale = torch.equal(candidato._decoder(a), ricaricato._decoder(a))
esito(ricaricato.cfg.ple_dim == 80 and uguale,
      f"ple_dim ricaricato = {ricaricato.cfg.ple_dim}, uscite identiche: {'si' if uguale else 'no'}")
del candidato, ricaricato

# 5. Mini-addestramento di una versione ridotta: la loss deve scendere.
print(f"\n5. Mini-addestramento ({args.steps} passi su un piccolo lotto di token casuali)")
ridotto = dict(n_layers=4, d_model=128, d_ff=512, n_heads=2, n_kv_heads=1, head_dim=64,
               local_window=32, attention_pattern="GLLG", max_seq_len=64, **CPU)
for nome, ple in (("versione ridotta del controllo, ple_dim 16", 16),
                  ("versione ridotta del candidato, ple_dim 20", 20)):
    torch.manual_seed(1337)
    modello = MiniPLE(MiniPLEConfig(ple_dim=ple, **ridotto))
    ottimizzatore = torch.optim.AdamW(modello.parameters(), lr=3e-3)
    lotto = torch.randint(0, 32_768, (4, 65))
    perdite = []
    for _ in range(args.steps):
        loss = modello(lotto[:, :-1], lotto[:, 1:])
        ottimizzatore.zero_grad()
        loss.backward()
        ottimizzatore.step()
        perdite.append(loss.item())
    esito(perdite[-1] < 0.5 * perdite[0],
          f"{nome}: loss da {perdite[0]:.2f} a {perdite[-1]:.2f}")

print("\nRisultato:", "TUTTO OK" if not errori else f"{len(errori)} controlli NON superati")
sys.exit(1 if errori else 0)
