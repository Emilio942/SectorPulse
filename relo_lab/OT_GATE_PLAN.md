# Wasserstein-Gate: Zielbild, fehlende Formeln, Messung
*(Stand: 2026-11-24, nach Audit + Cycles 6021–6026)*

## Ziel: Zwei-Ebenen-Kompetenzdefinition im Schwarm

1. **Wasserstein = Support-Filter (unüberwacht, billig):** Prüft, ob der Strom
   im bekannten Zustandsraum liegt, bevor der Spezialist aufgerufen wird.
2. **Residual-Test = Kompetenz-Definition (überwacht):** Entscheidet dort, wo
   die Geometrie nichts mehr sagt.

Scharfe Grenze zwischen beiden: **Kantorovich-Rubinstein**
`|E_μt[e_i] − E_μref[e_i]| ≤ K_i · W_1(μ_t, μ_ref)` mit `e_i(x) = ||f_i(x) − y(x)||`.

---

## Zuordnung: Ziel ↔ Projekt (Existiert bereits nach Audit)

| Ziel | Existiert als |
|---|---|
| Residual-Test = Kompetenz-Definition | `C_drift`, `eps_stop` (kausal in `core_v7.py`) |
| "Residual-Checks an den Grenzen" | Between-Scales-Regel, Cycle 6024 (Schwelle zwischen Innovations-Floor und Cross-Regime-Mismatch) |
| Support-Filter (Wasserstein) | **FEHLT** — bisher nur Voronoi-/Invariant-Gate |
| Expertengewichtete Metrik | **FEHLT** |

## Die vier fehlenden Formeln

**(a) Tail-Transfer-Lemma** — KR bindet nur Erwartungswerte; Gating braucht
P(e > ε). Über optimale Kopplung π: `e_i(x) ≤ e_i(x') + K_i·c(x,x')`, also
```
P_μt(e_i > ε) ≤ P_μref(e_i > ε − K_i·δ) + π(c(x,x') > δ)
```

**(b) K̂_i-Schätzer + Zertifikatsregel**
```
K_i ≤ ||A_i||_2 + L̂_y        (Ridge-Linear-Norm + Quantil der realisierten
                              Sensitivitäten ||y_{t+1}−y_t||/||x_{t+1}−x_t||)
accept  ⟺  W_{c,1} ≤ (ε − Ē_ref) / K̂_i
```

**(c) Sichtbarkeits-Lemma** — die Verschärfung des K_i→∞-Kriteriums:
```
|e_i(x) − e_i(x')| ≤ |f_i(x) − f_i(x')| + |y(x) − y(x')|
```
Der y-Term ist aus f_i allein nicht messbar → für jede aus f_i abgeleitete
Metrik existieren Welten mit W_c = 0 und ΔĒ = O(1).
**Entscheidend ist nicht die Größe von K_i, sondern ob der Bruch im
Modell-Output-Koordinaten sichtbar ist.** Unsichtbare Brüche ⇒ Residual-Test
irreduzibel.

**(d) Expertengewichtete Metrik (Jacobi/Fisher)**
```
c_i²(x,x') = (x−x')ᵀ J_{f_i}ᵀ Σ_i⁻¹ J_{f_i} (x−x')
```
Für Poly-Ridge geschlossen angebbar.

---

## Erste Messung (held-out, 2026-11-24)

| Paar | W1 | ΔĒ | K_eff |
|---|---|---|---|
| log3.9 → log3.68 (same family) | 0.13 | +0.060 | **0.46** |
| sine → sine+3% | 0.083 | +0.043 | **0.53** |
| sine → tent | 0.17 | +0.300 | **1.74** |
| tent → sine | 0.17 | **+1.06** (0.068 → 1.13) | **6.16** |

- **Same family: K_eff ≈ 0.4–0.6** → W1-Zertifikat funktioniert (Fall 1).
- **Cross-family: Kollaps bei moderater Distanz** (Fall 2 / False Negative
  bestätigt).
- **Neu: K_eff ist richtungsabhängig** (1.74 vs 6.16 gespiegelt) — K_i ist
  keine Experten-Eigenschaft, sondern eine (Experte, Strom)-Paar-Eigenschaft.
  Sichere Schranke braucht Supremum über Richtungen.
- Selbstbefund: frühere "4e-4"-Spezialistenfehler waren In-Sample; echter
  held-out-Floor poly-2/sine ≈ 0.057.

## Implementierungs-Rest (ein Session-Aufwand)

1. Sliced-W1-Gate in `core_v7.py` (GPU), Referenz-Puffer pro Sektor
   (burn-in only — kausal!).
2. K̂_i closed-form für Poly-Ridge + Zertifikatsregel vor das Residual-Tier.
3. FN/FP-Messung: (i) Periodenverdopplungsgrenze der Logistik-Map
   (Bifurkations-FN), (ii) sine/tent-Paar (Cross-Family-FN).
4. Tail-Transfer-Lemma numerisch validieren (Quantil-Transfer vs. MC).
