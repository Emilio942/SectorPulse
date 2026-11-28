# FRAGESTELLUNG FÜR DEN MUTATIONSLAUF
**Projekt:** SectorPulse / Re-Lo Framework — `SectorPulse.md` (Ledger, Cycles 5384–6039), Code: `relo_lab/core_v8.py` + `ot_gate.py`
**Datum:** 2026-11-24
**Status der Eingangsdaten:** Cycles 6021–6026 + 6039 = extern auditiert (verbindlich). Cycles 6027–6038 = **unverifiziert** (siehe Ledger Repair Note) — sie sind *Hypothesen*, keine Fakten.

---

## HAUPTFRAGE (eine Zeile, falsifizierbar)

> **Existiert auf der Fläche Δ(ρ, h, κ) ein kausal konsistenter Bereich mit Δ > 0, in dem der
> Re-Lo-Controller einen vorab registrierten, prior-symmetrischen, fair getunten statischen
> Test signifikant übertrifft — und durch welche Grenzfläche (Lyapunov-Ordnung? False-Abort-
> Ceiling aus Cycle 6027?) ist dieser Bereich nach oben und unten begrenzt?**

Dabei: Δ = J_ReLo − J_static; ρ = τ_reg/τ_exc; h = Prädiktionshorizont; κ = Cross-Regime-Mismatch.

---

## SUB-FRAGEN (in dieser Reihenfolge abzuarbeiten)

**Q1 — Reproduktion von Cycle 6030 unter Audit-Härte.**
Der unverifizierte Cycle 6030 behauptet, der Multi-Step-Horizont kippt Δ im Low-Contrast-Fall
positiv. Reproduziere das mit: (i) dem Causality-Selbsttest-Muster aus `test_core_v8.py`
(mechanische Invarianz: kein Zugriff auf y_{t+1} vor der Vorhersage, Burn-in-Standardisierung),
(ii) statischem Baseline mit **identischen Priors aus `prior_dataset`** (Gewicht identisch),
(iii) ≥ 5 Seeds, Mittelwert ± 95 %-CI.
**Vorregistrierte Vorhersage** (vor dem Lauf festgehalten, in die CSV-Kopfzeile schreiben):
Δ(h=1) < 0 für alle κ; Δ(h=8) > 0 für κ ≥ 0.03; die Umkehrhöhe h*(κ) wächst wie
ln(1/κ)/λ₁ (Lyapunov-Ordnung, Cycle 6017/6018).

**Q2 — Die Δ(ρ, h)-Fläche.**
Vollständige Vermessung: ρ ∈ logspace(0.5, 200, 14 Punkte), h ∈ {1, 2, 4, 8, 16},
3 Generatorfamilien (low-contrast logistic / SwitchedMaps / banded-drift).
Zuliefernde Antwort: die Grenzfläche Δ = 0 als Funktion (κ, h, ρ) und ob sie mit der
Lyapunov-Ordnung aus Q1 übereinstimmt.

**Q3 — Überlebt das Interior-Attraktor-Ergebnis von Cycle 6034 die strenge Symmetrie?**
6034 ist quarantäne-Resolution eines zuvor als Artefakt retraktierten Experiments.
Bedingung: statischer Baseline werden **dieselben Priors, dieselben Daten-Slices und dieselbe
Kausal-Metrik** gegeben (inkl. Abstentions-Kosten-Buchhaltung auf beiden Seiten).
Entscheidung: konvergiert Δ-Mutation weiterhin in einen Inner-Attraktor — oder kollabiert es
wieder in einen der beiden Grenzattraktoren (statischer Limes / Collapse-Kante, Cycle 6007/6012)?

**Q4 — Rekonstruiert die False-Abort-Ceiling (Cycle 6027) das originale Sweet-Spot-Fenster?**
Der originale Claim des Frameworks war ein Fenster [ρ_min, ρ_max] mit Innen-Maximum;
Cycle 6003 zeigte: ohne Fehler-Resonanz-Kopplung kein Innen-Maximum. Cycle 6027 (unverifiziert)
behauptet: q_FA > 0 erzeugt eine Decke (1 + q_FA·τ_exc)⁻¹ < 1, die ρ_max endlich macht.
**Frage:** Miss in einem System mit real gemessenem q_FA > 0 (False-Abort-Hazard aus dem
Controller selbst, NICHT injiziert) die Pure-Coverage-Kurve c_pure(ρ) und prüfe, ob
(a) sie gegen die Ceiling-Grenze sättigt und (b) J einen Innen-Maximizer trägt —
mit der geschlossenen Renewal-Formel aus 6027 als Vorhersage (Abweichung < 1e-3 auf GPU-MC).

---

## WAS ALS BELEG ZÄHLT (Audit-Kriterien — nicht verhandelbar)

1. **Jede Zahl in einer CSV-Zelle nachverfolgbar** (Zell-Adresse zitierbar, wie in Cycle 6039 praktiziert).
2. **Mechanischer Kausalitätstest besteht** (Muster: `test_core_v8.py` — Invarianz gegen
   Zukunftszugriff über alle Controller-Modi).
3. **Symmetrie:** beide Seiten der Δ-Vergleiche bekommen identische Priors, identische
   Daten-Slices, identische Metrik inkl. Abstentions-Buchhaltung.
4. **Vorregistrierte Vorhersagen** stehen VOR dem Lauf in der CSV/dem Report; Post-hoc-Anpassungen
   sind als solche zu markieren.
5. **Alle Modi werden berichtet** (keine Best-Mode-Only-Zusammenfassung — Cycle 6039 hat die
   korrekte Praxis vorgemacht: Modi-spezifische Zitate mit Modus-Namen).
6. **Keine Mixed-Slice-Aggregation** ohne Varianzangabe (Fehler aus 6013: „n ≥ 130" war falsch).

## WAS NICHT ALS BELEG ZÄHLT (explizite Nicht-Evidenz)

- In-Sample-Evaluation des statischen Tests oder der Spezialisten (Fehler aus exp_ga_delta, Cycle 6039).
- Gate-Entscheidungen gegen y_{t+1} in irgendeiner Form (Hindsight, Audit Cycle 6021).
- Priors, die dem Re-Lo aber nicht dem statischen Test gegeben werden (und umgekehrt).
- Vollstrom-Standardisierung oder Vollstrom-Rauschschätzung (Cycle 6021, Flaw #2/#3).
- Aggregation über Seeds ohne CI, oder Best-of-Grid ohne Basislinien-Angabe.
- Behauptungen über Periodizität ohne Orbit-Cycle-Check (Fehler aus Cycle 6021, Flaw #3a —
  r = 3.45 war „chaotisch" deklariert und war Period-4).

---

## PROTOKOLL

- Seeds ≥ 5 pro Zelle; Budget: GPU frei (RTX 3060), CPU 16 Kerne; Monte-Carlo ≥ 2^22 Samples
  pro Zelle für Renewal-Prüfungen.
- Ausgabe: ein CSV pro Frage (q1_*.csv … q4_*.csv) + ein Report mit je einer Tabelle pro Frage,
  in der **jede Zelle eine CSV-Referenz hat**.
- Am Ende: Selbst-Audit nach dem Muster von `test_ot_gate.py` + explizite Liste der
  eigenen Unsicherheiten (das ist das Qualitätsmerkmal von Cycle 6039: die gegenüberstellende
  Session hat einen echten Bug im fremden Code gefunden und offen benannt — genau so).
- Ledger-Eintrag erst nach Q1–Q4 als neuer Cycle (Nummer 6040 ff.); Verdict nur mit
  CSV-Zell-Belegen.

## KONTEXT-POINTER

- Verbindliche auditierte Basis: Cycles 6001–6003, 6006, 6009, 6012(a,b), 6016–6018, 6021–6026, 6039.
- Unverifizierte Hypothesen (zu prüfen, nicht zu glauben): Cycles 6027–6038.
- Zu widersprechende oder zu bestätigende Kernspannung: **6023 (Δ kausal negativ, One-Step)
  vs. 6030 (Δ positiv bei h ≥ h*)** — die Auflösung dieser Spannung ist der eigentliche
  Projektschluss.
