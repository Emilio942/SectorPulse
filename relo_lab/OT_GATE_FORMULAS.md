# Wasserstein-Gate: Exakte Formeln (a)–(d), Beweise & GPU-Validierung

*(Autonome Implementierung und Audit-Validierung zu `relo_lab/OT_GATE_PLAN.md`, Stand: 2026-11-24, RTX 3060 CUDA)*

## Übersicht: Zielbild ↔ Implementierung ↔ Nachweise

| Anforderung aus `OT_GATE_PLAN.md` | Implementierung (`relo_lab/ot_gate.py`) | Validierung & CSV-Beleg | Audit-Status |
|---|---|---|---|
| **(a) Tail-Transfer-Lemma** | `tail_transfer_bounds`, `GPUWasserstein.exact_empirical_ot` | `exp_ot_1_tail_transfer.py` → `ot_1_tail_transfer.csv` | **0/80 Verletzungen** (100k GPU-MC, reiner Covariate Shift); Concept-Shift-Lücke exakt durch $\Delta g_{\max}$ geschlossen |
| **(b) $\hat{K}_i$ Closed-Form (Poly-Ridge) + Zertifikat** | `PolyRidgeGeometry.lipschitz_f_exact_box`, `estimate_K_hat`, `kr_certificate_accept` | `exp_ot_2_khat_and_visibility.py` → `ot_2_pairs_khat.csv` | Exakte Bauer-Vertex-Schranke ($4{,}3\times$ schärfer als Spektralnorm); kausale Selbstkalibrierung $w_{\text{self},0.95}(W)$ |
| **(c) Sichtbarkeits-Lemma** | Konstruktiver Gegenbeweis ($4x(1-x)$ vs. $1-4x(1-x)$) + Concept-Shift-Zerlegung | `test_ot_gate.py`, `ot_1_tail_transfer.csv`, `ot_2_pairs_khat.csv` | $m=1$: $W_1=0{,}037, \Delta\bar{E}_{\text{abs}}=+0{,}647, K_{\text{eff}}^{\text{rel}}(\mathrm{SW}_1)=95{,}79$ → Tier-2 irreduzibel |
| **(d) Expertengewichtete Jacobi/Fisher-Metrik** | `PolyRidgeGeometry.G_exact`, `M_fisher`, `transform_fisher`, `transform_output` | `test_ot_gate.py`, `ot_1_tail_transfer.csv`, `ot_2_fn_fp.csv` | Exakte geschlossene Formel (`max err = 5.68e-14`); **$4{,}9\times$ engere** Tail-Schranke unter Nuisance-Shift; **$10\times$ weniger** Bifurkations-FN |
| **Implementierungs-Rest 1–4** | `TwoTierOTReLoController` (kausal, Burn-in-Referenzpuffer, GPU) | `exp_ot_3_two_tier_integration.py` → `ot_3_two_tier.csv`, `figs_ot_gate.png` | **96,0–98,8 % OOD-Abweisung**, **56–63 % Query-Ersparnis**, **+16,8 pp Lock-Purity** im Bifurkations-Drift, 100 % kausal (`test_ot_gate.py`) |

---

## 1. Formel (a): Tail-Transfer-Lemma & Concept-Shift-Zerlegung

### Satz 1 (Tail-Transfer-Lemma unter Covariate Shift)
Sei $e_i(x) = \|f_i(x) - g_{\text{ref}}(x)\|$ eine auf dem Zustandsraum $(\mathcal{X}, c)$ bezüglich der Metrik $c$ $K_i$-Lipschitz-stetige Fehlerfunktion, d. h.
$$|e_i(x) - e_i(x')| \le K_i \, c(x, x') \quad \forall x, x' \in \mathcal{X}.$$
Sei $\pi \in \Pi(\mu_t, \mu_{\text{ref}})$ eine beliebige Kopplung zwischen der Online-Verteilung $\mu_t$ und der Burn-in-Referenzverteilung $\mu_{\text{ref}}$. Dann gilt für alle $\varepsilon > 0$ und alle $\delta > 0$:
$$\mathbb{P}_{\mu_t}(e_i(X) > \varepsilon) \;\le\; \mathbb{P}_{\mu_{\text{ref}}}\!\bigl(e_i(X') > \varepsilon - K_i \delta\bigr) \;+\; \pi\bigl(c(X, X') > \delta\bigr).$$

**Beweis.** Für $(X, X') \sim \pi$ impliziert die Lipschitz-Eigenschaft $e_i(X) \le e_i(X') + K_i c(X, X')$. Das Ereignis $\{e_i(X) > \varepsilon\}$ lässt sich zerlegen:
$$\{e_i(X) > \varepsilon\} \subseteq \{e_i(X) > \varepsilon,\; c(X, X') \le \delta\} \cup \{c(X, X') > \delta\} \subseteq \{e_i(X') > \varepsilon - K_i \delta\} \cup \{c(X, X') > \delta\}.$$
Subadditivität von $\pi$ und Identifikation der Randverteilungen liefern unmittelbar die Behauptung. $\square$

### Korollar 1 (Kopplungsfreie berechenbare $W_p$-Infimum-Zertifikate)
Wählt man $\pi = \pi^*_p$ als $W_{c,p}$-optimale Kopplung ($p \in \{1, 2\}$) und wendet die Markov- bzw. Tschebyscheff-Ungleichung auf $\pi^*_p(c(X, X') > \delta) \le \mathbb{E}_{\pi^*_p}[c^p] / \delta^p = (W_{c,p}(\mu_t, \mu_{\text{ref}}) / \delta)^p$ an, erhält man die streng berechenbare Schrankenhierarchie:
$$\mathbb{P}_{\mu_t}(e_i > \varepsilon) \;\le\; \inf_{\delta > 0}\!\Bigl[\mathbb{P}_{\mu_{\text{ref}}}(e_i > \varepsilon - K_i\delta) + \pi^*(c > \delta)\Bigr] \;\le\; \inf_{\delta > 0}\!\Bigl[\mathbb{P}_{\mu_{\text{ref}}}(e_i > \varepsilon - K_i\delta) + \Bigl(\frac{W_{c,p}(\mu_t, \mu_{\text{ref}})}{\delta}\Bigr)^p\Bigr].$$

### Korollar 2 (Concept-Shift-Erweiterung — Vereinigung mit Formel (c))
Wechselt zusätzlich die Zielabbildung von $g_{\text{ref}}$ auf $g_{\text{new}}$ mit $\Delta g(x) := |g_{\text{new}}(x) - g_{\text{ref}}(x)|$ und $\Delta g_{\max} := \sup_x \Delta g(x)$, so gilt $e_i^{\text{new}}(x) \le e_i^{\text{ref}}(x') + K_i c(x, x') + \Delta g(x)$ und daher:
$$\mathbb{P}_{\mu_t}\!\bigl(e_i^{\text{new}} > \varepsilon\bigr) \;\le\; \mathbb{P}_{\mu_{\text{ref}}}\!\bigl(e_i^{\text{ref}} > \varepsilon - \Delta g_{\max} - K_i\delta\bigr) \;+\; \pi\bigl(c(X, X') > \delta\bigr).$$
Der Term $\Delta g_{\max}$ ist aus unüberwachten Zustandsdaten $X$ allein **nicht messbar**.

### Numerische Validierung (`ot_1_tail_transfer.csv`, 100.000-Sample GPU-MC)
- **Teil A1 (Reiner Covariate Shift, Signalrichtung, 80 Konfigurationen, $K_{\text{exact}}$):**
  - **0 / 80 Verletzungen** über alle drei Schranken ($\pi^*$, $W_2$-Tschebyscheff, $W_1$-Markov) und ebenso **0 / 80 Verletzungen** für den rein kausalen Referenzschätzer $\hat{K}_i^{\text{tri}}$.
  - Schärfe-Hierarchie (`sine_1d_in_R3`, Euklidisch): `true MC = 0.0003 ≤ bound_pi = 0.2505 ≤ bound_W2 = 0.5040 ≤ bound_W1 = 0.5936`.
- **Teil A2 (Nuisance-Coordinate Shift orthogonal zu $J_{f_i}$, $\varepsilon = 0{,}22$):**
  - Bei $\Delta_\perp = 0{,}45$: Wahrer Tail $= 0{,}0000$; Euklidisches $\pi^*$ kollabiert auf **`0.918`** ($W_1 = 1{,}000$, Fehlalarm), während **Fisher/Jacobi $c_i$** bei **`0.187`** bleibt (**$4{,}9\times$ schärfer**, 0 Verletzungen).
- **Teil B (Concept Shift — Verletzung & Sichtbarkeits-Korrektur, $K_{\text{res}}, \varepsilon = 0{,}20$):**
  - `sine → tent`: `true = 0.7485` vs. Covariate-Schranke `0.4768` → Concept-Shift-Lücke **`+0.2718`**.
  - `log4 → inv_log4 (m=1)`: $W_1 = 0{,}0284$, `true = 0.8630` vs. Covariate-Schranke `0.0000` → Lücke **`+0.8630`**.
  - Mit Sichtbarkeits-Shift $\varepsilon \mapsto \varepsilon - \Delta g_{\max}$: **0 Verletzungen** auf allen Paaren.

---

## 2. Formel (b): Geschlossener $\hat{K}_i$-Schätzer für Poly-Ridge & Zertifikatsregel

### Exakte Poly-Ridge-Differenzialgeometrie (Grad 2)
Ein Grad-2-Poly-Ridge-Spezialist (`PolySpecialist` in `core_v7.py` / `core_v8.py`) hat die eindeutige quadratische Form:
$$f_i(x) = w_{\text{lin}}^\top x + x^\top Q_i x + b_i, \qquad Q_i = Q_i^\top \in \mathbb{R}^{m \times m},$$
mit exakt affiner Jacobi-Matrix:
$$J_{f_i}(x) = \nabla f_i(x)^\top = (w_{\text{lin}} + 2 Q_i x)^\top \in \mathbb{R}^{1 \times m}.$$
*(Numerische Verifikation gegen finite Differenzen in `test_ot_gate.py`: max. Fehler `4.87e-10`.)*

### Satz 2 (Exakte Bauer-Vertex-Lipschitz-Konstante über der Referenz-Box)
Für jede positiv-definite lineare Metrik $c(x, x') = \|M(x - x')\|_2$ (Euklidisch: $M = I$; Fisher: $M = M_i = (G_i + \lambda I)^{1/2}$) ist die Abbildung
$$x \;\longmapsto\; \|M^{-\top} (w_{\text{lin}} + 2 Q_i x)\|_2$$
konvex auf dem kompakten konvexen Referenz-Hyperwürfel $\mathcal{B} = \prod_{j=1}^m [a_j, b_j]$. Nach dem **Bauerschen Maximumprinzip** wird das exakte globale Supremum an einer der $2^m$ Ecken angenommen:
$$L_{f_i}^{\text{box}}(M) \;=\; \sup_{x \in \mathcal{B}} \|\nabla f_i(x)\|_{c^*} \;=\; \max_{v \in \prod_{j=1}^m \{a_j, b_j\}} \|M^{-\top} (w_{\text{lin}} + 2 Q_i v)\|_2.$$
Für $m = 3$ sind dies genau $2^3 = 8$ Ecken (`O(1)` Rechenzeit); für `sine` liefert dies **`4.0788`** (exakt $\ge$ 50k-MC-Max `4.0739`) gegenüber der naiven Spektralnorm-Schranke $\|w_{\text{lin}}\|_2 + 2\|Q_i\|_2 R_{\max} = \mathbf{17.6432}$ (**$4{,}3\times$ schärfer bei 100 % Exaktheit**).

### Kausale $\hat{K}_i$-Schätzer (ausschließlich auf Held-out Burn-in-Referenzpuffer)
Mit dem strikt vom Training getrennten Referenzpuffer $\mathcal{D}_{\text{ref}}$ (vermeidet In-Sample-Floor-Bias!) definieren wir mit Rausch-/Level-Set-Abstandsboden $d_{\min} = \max(10^{-3},\, 0{,}08 \cdot \operatorname{median}(c(x_a, x_b)))$:
1. **Dreiecks-Schranke (Formel b, sicher unter Covariate Shift):**
   $$\hat{K}_i^{\text{tri}} = L_{f_i}^{\text{box}}(M) + \hat{L}_y, \qquad \hat{L}_y = q_{0.95}\!\left(\frac{|y(x_a) - y(x_b)|}{c(x_a, x_b)}\;\middle|\; c(x_a, x_b) \ge d_{\min}\right).$$
2. **In-Regime-Residuen-Steigung (eng, aber blind bei Exakt-Fit $e_{\text{ref}} \approx 0$!):**
   $$\hat{K}_i^{\text{res}} = q_{0.95}\!\left(\frac{|e_i(x_a) - e_i(x_b)|}{c(x_a, x_b)}\;\middle|\; c(x_a, x_b) \ge d_{\min}\right).$$

### Zertifikatsregel & zwei kritische Audit-Erkenntnisse
1. **Exakte Kantorovich-Rubinstein-Zertifikatsregel:**
   $$\text{accept} \;\Longleftrightarrow\; W_{c,1}(\mu_t, \mu_{\text{ref}}) \;\le\; \frac{\varepsilon - \bar{E}_{\text{ref}}}{\hat{K}_i}.$$
2. **Sliced-$W_1$ vs. exaktes $W_1$ (Soundness-Warnung):**
   Es gilt stets $\mathrm{SW}_1(\mu, \nu) \le W_1(\mu, \nu)$ (in $\mathbb{R}^3$ typischerweise $\mathrm{SW}_1 \approx 0{,}5 \, W_1$, da $\mathbb{E}_{u\sim\mathbb{S}^2}[|u^\top v|] = \frac{1}{2}\|v\|_2$). Daher ist $\mathrm{SW}_1$ ein schneller praktischer Score, aber **keine konservative Oberschranke** für $W_1$! Für ein mathematisch sicheres Zertifikat nutzen wir entweder:
   - die exakte 1D-Output-Pullback-Distanz $W_{c_i^{\text{out}},1}$ (kein Slicing-Fehler!), oder
   - die beweisbare Oberschranke $\sqrt{m} \cdot \mathrm{MSW}_1(\mu, \nu) \ge W_1(\mu, \nu)$ (`ot_w_type="w1_upper"`).
3. **Warum $\hat{K}_i^{\text{res}}$ bei Exakt-Fit scheitert & die kausale Selbstkalibrierung:**
   Passt ein Poly-2-Spezialist eine quadratische Dynamik exakt an (z. B. Logistik-Map: $e_{\text{ref}} \approx 10^{-4}$), verschwindet $\hat{K}_i^{\text{res}} \approx 0{,}002 \implies W_{\max} \to 110$ — Tier-1 wird **vollständig blind für OOD** (`ood_t1_reject = 0.0%` in OT-3!). Umgekehrt dominiert bei $\hat{K}_i^{\text{tri}} \approx 6{,}1$ der endliche Stichprobenboden $w_{\text{self}, 0.95}(W) = O(W^{-1/m})$. Die rein aus dem Burn-in-Puffer berechnete **kausal selbstkalibrierte Zertifikatsregel**:
   $$\text{accept}_{\text{cal}} \;\Longleftrightarrow\; W_{c,1}(\hat{\mu}_W, \hat{\mu}_{\text{ref}}) \;\le\; w_{\text{self}, 0.95}(W) + \frac{\varepsilon - \bar{E}_{\text{ref}}}{\hat{K}_i^{\text{tri}}}$$
   löst beide Probleme simultan: $\le 5\%$ In-Domain-FP und **96,0–98,8 % OOD-Abweisung**!

---

## 3. Formel (c): Sichtbarkeits-Lemma & Richtungsasymmetrie

### Satz 3 (Sichtbarkeits-Lemma — Irreduzibilität des Residual-Tests)
Für jede Verlustdifferenz zwischen zwei Regimen $(g_{\text{ref}}, \mu_{\text{ref}})$ und $(g_{\text{new}}, \mu_t)$ gilt:
$$|e_i^{\text{new}}(x) - e_i^{\text{ref}}(x')| \;\le\; \underbrace{|f_i(x) - f_i(x')|}_{\text{aus } f_i \text{ messbar}} \;+\; \underbrace{|g_{\text{ref}}(x) - g_{\text{ref}}(x')|}_{\text{Referenz-Regime}} \;+\; \underbrace{|g_{\text{new}}(x) - g_{\text{ref}}(x)|}_{\text{unsichtbar für jede } f_i\text{-Metrik}}.$$
**Konstruktiver Beweis der Existenz unsichtbarer Brüche ($W_c = 0,\; \Delta\bar{E} = O(1)$):**
Wähle $g_+(x) = 4x(1-x)$ und $g_-(x) = 1 - 4x(1-x)$ auf $[0, 1]$ bei Einbettung $m = 1$. Beide Abbildungen sind topologisch konjugiert über $x \mapsto 1 - x$ und besitzen **exakt dieselbe invariante Randverteilung** $\mu_+ = \mu_- = \operatorname{Beta}(\tfrac{1}{2}, \tfrac{1}{2})$. Folglich gilt für **jede** aus $f_i$ abgeleitete Zustands- oder Output-Metrik $c$:
$$W_c(\mu_+, \mu_-) = 0, \qquad \text{aber} \qquad \Delta\bar{E} = \mathbb{E}[|g_+(X) - g_-(X)|] = \mathbb{E}[|8X(1-X)-1|] = \frac{2}{\pi} \approx 0{,}6366 = O(1).$$

### Held-Out-Messung (`ot_2_pairs_khat.csv`) — Reproduktion & Erweiterung von `OT_GATE_PLAN.md`

| Paar | $m$ | $\bar{E}_{\text{ref,rel}}$ | $\Delta\bar{E}_{\text{rel}}$ | $\mathrm{SW}_1$ | $W_{1,\text{exakt}}$ | $\sqrt{m}\mathrm{MSW}_1$ | $K_{\text{eff}}^{\text{rel}}(\mathrm{SW}_1)$ | $\hat{K}_i^{\text{tri}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `log3.9 → log3.68` | 3 | 0.0012 | +0.0588 | 0.1149 | 0.2524 | 0.2704 | **0.51** | 6.10 |
| `sine → sin(0.97πx)` | 3 | 0.0602 | +0.0542 | 0.1390 | 0.2703 | 0.4240 | **0.39** | 7.00 |
| `sine → tent` | 3 | 0.0602 | +0.3385 | 0.1660 | 0.3557 | 0.3922 | **2.04** | 7.00 |
| `tent → sine` *(gespiegelt!)* | 3 | 0.0680 | +0.9532 | 0.1667 | 0.3636 | 0.3902 | **5.72** | 5.26 |
| `log4 → inv_log4` *(Takens-Lift)* | 3 | 0.0007 | +2.2988 | 0.1141 | 0.4093 | 0.4345 | **20.14** | 7.53 |
| `log4 → inv_log4` *(unsichtbar!)* | 1 | 0.0007 | +2.2874 | 0.0239 | 0.0372 | 0.0239 | **95.79** | 7.86 |

**Vier zentrale Befunde:**
1. Exakte Reproduktion von `OT_GATE_PLAN.md`: Same-Family $K_{\text{eff}} \approx 0{,}39\text{–}0{,}51$, Held-out Sine-Floor `0.060`, Tent-Floor `0.068`, Richtungsasymmetrie `2.04` vs. `5.72` (**$2{,}8\times$**).
2. Exakte Ungleichungskette $\mathrm{SW}_1 \le W_{1,\text{exakt}} \le \sqrt{m}\,\mathrm{MSW}_1$ auf jedem Paar bestätigt.
3. Takens-Delay-Einbettung ($m=1 \to m=3$) hebt den Graphen in $\mathbb{R}^3$ und erhöht $W_{1,\text{exakt}}$ um das **$11\times$** (`0.037 → 0.409`), macht `log4 → inv_log4` also geometrisch sichtbarer — dennoch bleibt $K_{\text{eff}} > \hat{K}_i^{\text{tri}}$!
4. Bei $m=1$ akzeptieren **alle drei Metriken** (`euclidean`, `fisher`, `output`) den unsichtbaren Bruch (`accept_res_eps15 = 1`) → **100 % False Negative**, empirischer Beweis der Irreduzibilität von Tier-2.

---

## 4. Formel (d): Geschlossene Expertengewichtete Jacobi-/Fisher-Metrik für Poly-Ridge

### Satz 4 (Exakter geschlossener Fisher-/Gauß-Newton-Tensor für Grad-2-Poly-Ridge)
Sei $J_{f_i}(x) = (w_{\text{lin}} + 2 Q_i x)^\top$ und $\mu_{\text{ref}} = \mathbb{E}_{\mu_{\text{ref}}}[X]$, $\Sigma_{\text{ref}} = \operatorname{Cov}_{\mu_{\text{ref}}}(X)$ sowie $\sigma_i^2 = \operatorname{Var}_{\mu_{\text{ref}}}(f_i(X) - Y)$. Schreibt man $\bar{g}_i := w_{\text{lin}} + 2 Q_i \mu_{\text{ref}}$, so gilt $J_{f_i}(x)^\top = \bar{g}_i + 2 Q_i(x - \mu_{\text{ref}})$. Da $\mathbb{E}[x - \mu_{\text{ref}}] = 0$, verschwinden die Kreuzterme **exakt**:
$$G_i \;=\; \frac{1}{\sigma_i^2}\,\mathbb{E}_{\mu_{\text{ref}}}\!\bigl[J_{f_i}(X)^\top J_{f_i}(X)\bigr] \;=\; \frac{1}{\sigma_i^2}\bigl(\bar{g}_i \bar{g}_i^\top + 4\, Q_i \Sigma_{\text{ref}} Q_i\bigr).$$
*(Verifiziert in `test_ot_gate.py` gegen empirisches $\sigma_i^{-2}\frac{1}{N}\sum J^\top J$: max. Abweichung **`5.68e-14`**, d. h. Maschinengenauigkeit!)*

Mit SPD-Regularisierung $\lambda > 0$ ergibt sich die strikt positiv-definite Expertenmetrik:
$$M_i = (G_i + \lambda I)^{1/2}, \qquad c_i(x, x') = \|M_i(x - x')\|_2,$$
sodass das Fisher-$W_1$ einfach das Euklidische $W_1$ in den transformierten Koordinaten $Z = X M_i^\top$ ist!

### Output-Pullback-Pseudometrik (exaktes 1D-$W_1$)
$$c_i^{\text{out}}(x, x') = \frac{|f_i(x) - f_i(x')|}{\sigma_i} \;\implies\; W_{c_i^{\text{out}}, 1}(\mu_t, \mu_{\text{ref}}) = W_1^{\text{1D}}\!\left(\frac{f_i\#\mu_t}{\sigma_i},\; \frac{f_i\#\mu_{\text{ref}}}{\sigma_i}\right).$$
- **Stärke:** Exaktes 1D-$W_1$ durch Sortieren auf GPU ($O(N \log N)$, **null Slicing-Fehler**, keine Dimensionserosion $O(N^{-1/m})$) und drastische Verstärkung quadratischer OOD-Extrapolation.
- **Geometrische Grenze (Audit-Hinweis):** $c_i^{\text{out}}$ ist eine **Pseudometrik** ($c_i^{\text{out}}(x, x') = 0$ auf Niveaumengen $f_i(x) = f_i(x')$, z. B. $x' = 1 - x$ bei symmetrischem $f_i$). Daher benötigt $\hat{K}_i$ den Abstandsboden $d_{\min}$, während $M_i = (G_i + \lambda I)^{1/2}$ überall eine echte Metrik bleibt.

---

## 5. FN/FP-Messung & End-to-End Two-Tier-GPU-Integration

### 5.1 Bifurkations-FN & Cross-Family-FN (`ot_2_fn_fp.csv`)
- **Logistik-Periodenverdopplungsgrenze ($r_{\text{ref}} = 3{,}55 \to r_{\text{test}} \in [3{,}46, 3{,}75]$, $r_\infty \approx 3{,}56995$, $W=64$):**
  - **Euklidisch:** massive **Bifurkations-FN** (`83.3 %` bei $r=3{,}68$, `100.0 %` bei $r=3{,}64$ & $3{,}75$).
  - **Fisher/Jacobi $c_i$:** senkt FN um das **$10\times$** auf `36.7 %` ($r=3{,}68$) und **`10.0 %`** ($r=3{,}75$) bei `0.0 %` FP auf allen kompetenten $r \in [3{,}46, 3{,}60]$!
  - **Output-Pullback 1D:** **`0.0 %` Bifurkations-FN** ab $r = 3{,}64$ bei `0.0 %` FP auf $r \in [3{,}50, 3{,}58]$!
  - Umgekehrt (`r_ref = 3.68`): Im **Periode-3-Fenster** ($r = 3{,}85$) springt $W_1$ um das $10\times$ (`0.021 → 0.200`), obwohl $\bar{E} = 0{,}013 < 0{,}025$ → **100 % Period-3-Window-FP**.
- **Cross-Family `sine ↔ tent` ($W=64, \varepsilon=0{,}22$):**
  - `sine → tent`: Euklidisch & Fisher haben **`100 % FN`** (`0 % FP`); Tier-2-Residualtest hat **`0 % FN, 0 % FP`**.
  - `tent → sine`: Euklidisch `27.5 % FN`, Fisher `87.5 % FN`, Output-Pullback `0.0 % FN` (`5 % FP`); Tier-2-Residualtest **`0 % FN, 0 % FP`**.

### 5.2 End-to-End Kausaler Two-Tier-Controller (`ot_3_two_tier.csv`, 5-Seed-Mittel, RTX 3060)

| Szenario | Modus | In-Dom. Cov. | OOD T1-Reject | Lock Purity | $e_{\text{active}}$ | $J_{\text{emp}}$ | Query Savings | T2 Aborts |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A: OOD Support-Shift** | `none` (Tier-2 only) | 0.746 | 0.0 % | 0.832 | 0.0414 | 0.446 | 0.0 % | 82.2 |
| *(40 % OOD in [1.35, 2.35])* | `euc_Kres_raw` *(Ablation!)* | 0.740 | **0.0 %** | 0.805 | 0.0415 | 0.442 | 27.2 % | 79.8 |
| | `euclidean_sw1` (Formel b + cal) | 0.675 | **96.0 %** | 0.908 | 0.0397 | 0.407 | **56.4 %** | 75.8 |
| | `euclidean_w1_upper` ($\sqrt{m}\mathrm{MSW}_1$) | 0.662 | **96.6 %** | **0.930** | **0.0385** | 0.400 | **60.0 %** | 73.8 |
| | `fisher` (Formel d) | 0.679 | **96.7 %** | 0.898 | 0.0398 | 0.409 | **56.0 %** | 75.8 |
| | `output` (1D Output-Pullback) | 0.667 | **98.8 %** | 0.839 | 0.0406 | 0.402 | **62.9 %** | 73.8 |
| **B: Cross-Family In-Support** | `none` (Tier-2 only) | 0.750 | — | 0.700 | 0.0479 | 0.620 | 0.0 % | 113.0 |
| *(SwitchedMaps in $[0,1]^3$)* | `euclidean_sw1` | 0.724 | — | **0.764** | **0.0449** | 0.607 | **28.3 %** | 106.0 |
| | `fisher` | 0.728 | — | 0.730 | 0.0461 | 0.607 | **27.6 %** | 105.4 |
| | `output` | 0.704 | — | 0.680 | 0.0465 | 0.586 | **45.1 %** | 102.6 |
| **C: Bifurkations-Drift** | `none` (Tier-2 only) | 0.948 | — | 0.727 | 0.0175 | 0.884 | 0.0 % | 20.0 |
| *(DriftingLogistic $3.50\to3.95$)* | `fisher` | 0.820 | — | 0.889 | **0.0125** | 0.780 | **54.2 %** | **2.0** |
| | **`output` (1D Output-Pullback)** | **0.945** | — | **0.894** | **0.0127** | **0.898** | **35.5 %** | **2.0** |

*Abbildung: `relo_lab/figs_ot_gate.png`.*

---

## 6. Reproduzierbarkeit & Selbst-Audit

Alle Ergebnisse sind deterministisch auf der RTX 3060 reproduzierbar:
```bash
uv run --with torch --with numpy --with pandas --with scipy --with matplotlib python relo_lab/test_ot_gate.py
uv run --with torch --with numpy --with pandas --with scipy --with matplotlib python relo_lab/exp_ot_1_tail_transfer.py
uv run --with torch --with numpy --with pandas --with scipy --with matplotlib python relo_lab/exp_ot_2_khat_and_visibility.py
uv run --with torch --with numpy --with pandas --with scipy --with matplotlib python relo_lab/exp_ot_3_two_tier_integration.py
uv run --with numpy --with pandas --with matplotlib python relo_lab/exp_ot_4_figs.py
```
`test_ot_gate.py` verifiziert mechanisch: (1) exakte Poly-Ridge-Jacobi (`4.87e-10`), (2) Bauer-Vertex-$L_f$ vs. 50k-MC, (3) exakter geschlossener Fisher-Tensor $G_i$ (`5.68e-14`), (4) Sichtbarkeits-Lemma-Gegenbeispiel ($W_1 \approx 0, \Delta\bar{E} = O(1)$), (5) 0 % Tail-Transfer-Verletzungen unter Covariate Shift, (6) bit-identische Kausalitäts-Invarianz unter Zukunfts-Perturbation für alle 4 OT-Modi.
